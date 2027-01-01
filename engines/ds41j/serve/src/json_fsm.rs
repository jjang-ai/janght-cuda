//! Clean-room zero-dependency Compiled JSON Schema Finite State Machine (FSM)
//! with 256-slot FNV-1a Vocabulary Bitmask LRU for guaranteed-valid structured
//! outputs (`response_format: json_object | json_schema`, Responses `text.format`).
//!
//! Supported JSON Schema features:
//! - `type`: `"object"`, `"array"`, `"string"`, `"integer"`, `"number"`, `"boolean"`, `"null"`,
//!   and union type arrays (e.g. `["string", "null"]`).
//! - `properties`, `required`,
//!   `additionalProperties` (`false`, `true`, or sub-schema).
//! - `enum` (string/scalar canonical JSON literals), `const`.
//! - `items`, `minItems`, `maxItems` for arrays.
//! - `anyOf` / `oneOf` (bounded NFA state-set tracking).
//! - Local `$ref` into `$defs` / `definitions` (depth-bounded).
//! - Thinking-mode passthrough (`<think>...</think>` before JSON starts).

use crate::dsml::{StreamEvent, StreamingDsmlParser, DSML_CALLS_OPEN};
use crate::tokenizer::ModelTokenizer;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const MAX_DEPTH: usize = 32;
const MAX_ACTIVE_BRANCHES: usize = 32;
const MAX_REF_DEPTH: usize = 16;
const MAX_UNION_STEPS: usize = 1_000_000;
pub const BITMASK_LRU_SLOTS: usize = 256;

#[derive(Clone, Debug)]
pub enum AdditionalProps {
    False,
    True,
    Schema(u32),
}

#[derive(Clone, Debug)]
pub enum SchemaNode {
    Any,
    Object {
        /// Sorted/ordered `(key, value_node_id, quoted_key_bytes)`.
        props: Vec<(String, u32, Vec<u8>)>,
        required_mask: u64,
        required_high: Vec<usize>,
        required_groups: Vec<Vec<usize>>,
        // Indices sorted by quoted spelling for matching closed keys.
        key_order: Vec<usize>,
        additional: AdditionalProps,
    },
    Array {
        items: u32,
        min_items: usize,
        max_items: Option<usize>,
    },
    String,
    Integer,
    Number,
    Boolean,
    Null,
    /// Exact canonical JSON literal byte strings (e.g. `b"\"red\""`, `b"42"`, `b"true"`).
    Enum(Vec<Vec<u8>>),
    AnyOf(Vec<u32>),
}

/// Immutable compiled schema arena with a stable 64-bit FNV-1a schema fingerprint.
#[derive(Debug)]
pub struct CompiledSchema {
    pub nodes: Vec<SchemaNode>,
    pub root: u32,
    pub fingerprint: u64,
}

impl CompiledSchema {
    /// Generic `{"type": "json_object"}` schema (any valid JSON object).
    pub fn json_object() -> Arc<Self> {
        let nodes = vec![
            SchemaNode::Any,
            SchemaNode::Object {
                props: Vec::new(),
                required_mask: 0,
                required_high: Vec::new(),
                required_groups: Vec::new(),
                key_order: Vec::new(),
                additional: AdditionalProps::True,
            },
        ];
        Arc::new(Self {
            nodes,
            root: 1,
            fingerprint: fnv1a_bytes(b"__json_object__"),
        })
    }

    /// Compile a JSON Schema object into a flat arena.
    pub fn compile(schema: &Value) -> Result<Arc<Self>, String> {
        // Fields ignored by the old union path may use unsupported schemas.
        // If compiling them fails, keep accepting the original request.
        Self::compile_inner(schema, true).or_else(|_| Self::compile_inner(schema, false))
    }

    fn compile_inner(schema: &Value, use_groups: bool) -> Result<Arc<Self>, String> {
        let mut nodes = vec![SchemaNode::Any];
        let defs = collect_defs(schema);
        let mut refs = Refs { use_groups, ..Refs::default() };
        let root = compile_node(schema, &defs, &mut refs, &mut nodes, 0)?;
        // Each `$ref` target is compiled once: a recursive schema becomes a cycle, not a tree.
        while let Some((target, id)) = refs.todo.pop() {
            let node = compile_node(defs[&target], &defs, &mut refs, &mut nodes, 0)?;
            nodes[id as usize] = SchemaNode::AnyOf(vec![node]);
        }
        flatten_unions(&mut nodes)?;
        let canon = serde_json::to_vec(schema).unwrap_or_default();
        let fingerprint = fnv1a_bytes(&canon);
        Ok(Arc::new(Self {
            nodes,
            root,
            fingerprint,
        }))
    }
}

/// Point every `AnyOf` straight at the nodes it ends in. `$ref`s can chain them to any depth and back to themselves,
/// so following them while decoding could overflow the stack.
fn flatten_unions(nodes: &mut [SchemaNode]) -> Result<(), String> {
    let mut seen = vec![usize::MAX; nodes.len()];
    let mut steps = 0;
    // A `$ref` target has a higher id than the reference, so going down meets most unions already flat.
    for u in (0..nodes.len()).rev() {
        if !matches!(nodes[u], SchemaNode::AnyOf(_)) {
            continue;
        }
        let mut leaves = Vec::new();
        let mut todo = vec![u as u32];
        while let Some(id) = todo.pop() {
            if std::mem::replace(&mut seen[id as usize], u) == u {
                continue;
            }
            if let SchemaNode::AnyOf(subs) = &nodes[id as usize] {
                steps += subs.len();
                if steps > MAX_UNION_STEPS {
                    return Err("json_schema has too many nested unions".to_string());
                }
                todo.extend(subs.iter().rev());
            } else {
                leaves.push(id);
            }
        }
        nodes[u] = SchemaNode::AnyOf(leaves);
    }
    Ok(())
}

fn collect_defs(root: &Value) -> HashMap<String, &Value> {
    let mut defs = HashMap::new();
    if let Some(obj) = root.as_object() {
        for key in ["$defs", "definitions"] {
            if let Some(m) = obj.get(key).and_then(|v| v.as_object()) {
                for (k, v) in m {
                    // Escape each JSON Pointer token before joining it to the path.
                    let token = k.replace('~', "~0").replace('/', "~1");
                    defs.insert(format!("#/{key}/{token}"), v);
                    if token != *k {
                        // Preserve literal references unless a standard pointer takes precedence.
                        defs.entry(format!("#/{key}/{k}")).or_insert(v);
                    }
                }
            }
        }
    }
    defs
}

/// The node of every `$ref` target met so far, and the targets still to compile.
#[derive(Default)]
struct Refs {
    use_groups: bool,
    ids: HashMap<String, u32>,
    todo: Vec<(String, u32)>,
}

/// Types an enum item can have, as bits in the order of the names below.
fn declared_types(declared: Option<&Value>) -> u8 {
    const NAMES: [&str; 7] = ["null", "boolean", "string", "number", "integer", "array", "object"];
    let bit = |t: &Value| NAMES.iter().position(|n| t.as_str() == Some(n)).map_or(u8::MAX, |i| 1 << i);
    let bits = match declared {
        Some(Value::Array(types)) => types.iter().fold(0, |bits, t| bits | bit(t)),
        Some(t) => bit(t),
        None => 0,
    };
    if bits == 0 { u8::MAX } else { bits }
}

fn type_bits(item: &Value) -> u8 {
    match item {
        Value::Null => 1,
        Value::Bool(_) => 2,
        Value::String(_) => 4,
        Value::Number(n) if n.as_f64().is_some_and(|n| n.fract() == 0.0) => 8 | 16,
        Value::Number(_) => 8,
        Value::Array(_) => 32,
        Value::Object(_) => 64,
    }
}

// Only a list of required keys per branch can be checked at object close.
// The indices follow the same property iteration order as the object compiler.
fn required_groups(schema: &Value, choices: &[Value]) -> Option<Vec<Vec<usize>>> {
    if choices.is_empty() || schema.get("type")? != "object" || schema.get("oneOf").is_some() {
        return None;
    }
    let fields = schema.get("properties")?.as_object()?;
    let indices: HashMap<_, _> = fields.keys().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
    let mut groups = Vec::new();
    for choice in choices {
        if choice.as_object()?.len() != 1 {
            return None;
        }
        let keys = choice.get("required")?.as_array()?;
        let mut group = Vec::with_capacity(keys.len());
        for key in keys {
            group.push(*indices.get(key.as_str()?)?);
        }
        groups.push(group);
    }
    Some(groups)
}

fn compile_node(
    val: &Value,
    defs: &HashMap<String, &Value>,
    refs: &mut Refs,
    nodes: &mut Vec<SchemaNode>,
    depth: usize,
) -> Result<u32, String> {
    if depth >= MAX_REF_DEPTH {
        return Ok(0); // SchemaNode::Any fallback on excessive depth
    }
    let Some(obj) = val.as_object() else {
        if val.as_bool() == Some(true) {
            return Ok(0);
        }
        return Err("JSON schema node must be an object or boolean".to_string());
    };

    if let Some(r) = obj.get("$ref").and_then(|v| v.as_str()) {
        if let Some(&id) = refs.ids.get(r) {
            return Ok(id);
        }
        if defs.contains_key(r) {
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Any); // replaced once the target is compiled
            refs.ids.insert(r.to_string(), id);
            refs.todo.push((r.to_string(), id));
            return Ok(id);
        }
        return Err(format!("unresolved local $ref '{r}' in json_schema"));
    }

    // `const`
    if let Some(c) = obj.get("const") {
        let lit = serde_json::to_vec(c).map_err(|e| format!("invalid const in schema: {e}"))?;
        let id = nodes.len() as u32;
        nodes.push(SchemaNode::Enum(vec![lit]));
        return Ok(id);
    }

    // `enum`
    if let Some(arr) = obj.get("enum").and_then(|v| v.as_array()) {
        if arr.is_empty() {
            return Err("json_schema enum must not be empty".to_string());
        }
        let mut lits = Vec::with_capacity(arr.len());
        // A schema whose type matches no choice still gets an answer from the list.
        let mut types = declared_types(obj.get("type"));
        if !arr.iter().any(|item| type_bits(item) & types != 0) {
            types = u8::MAX;
        }
        for item in arr {
            if type_bits(item) & types == 0 {
                continue;
            }
            let lit =
                serde_json::to_vec(item).map_err(|e| format!("invalid enum item in schema: {e}"))?;
            lits.push(lit);
        }
        lits.sort_unstable();
        lits.dedup();
        let id = nodes.len() as u32;
        nodes.push(SchemaNode::Enum(lits));
        return Ok(id);
    }

    // `anyOf` / `oneOf`
    let mut groups = None;
    for union_key in ["anyOf", "oneOf"] {
        if let Some(arr) = obj.get(union_key).and_then(|v| v.as_array()) {
            if refs.use_groups && union_key == "anyOf" {
                groups = required_groups(val, arr);
                if groups.is_some() {
                    break; // Compile the enclosing object once, including all field schemas.
                }
            }
            if arr.is_empty() {
                return Err(format!("json_schema {union_key} must not be empty"));
            }
            let mut branches = Vec::with_capacity(arr.len());
            for sub in arr {
                branches.push(compile_node(sub, defs, refs, nodes, depth + 1)?);
            }
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::AnyOf(branches));
            return Ok(id);
        }
    }

    // `type` can be a string or array of strings
    if let Some(t_arr) = obj.get("type").and_then(|v| v.as_array()) {
        let mut branches = Vec::with_capacity(t_arr.len());
        for (i, t) in t_arr.iter().enumerate() {
            if let Some(ts) = t.as_str().filter(|_| !t_arr[..i].contains(t)) {
                let mut sub = obj.clone();
                sub.insert("type".to_string(), Value::String(ts.to_string()));
                branches.push(compile_node(&Value::Object(sub), defs, refs, nodes, depth + 1)?);
            }
        }
        if branches.is_empty() {
            return Ok(0);
        }
        if branches.len() == 1 {
            return Ok(branches[0]);
        }
        let id = nodes.len() as u32;
        nodes.push(SchemaNode::AnyOf(branches));
        return Ok(id);
    }

    let ty = obj.get("type").and_then(|v| v.as_str()).unwrap_or_else(|| {
        if obj.contains_key("properties") || obj.contains_key("required") {
            "object"
        } else if obj.contains_key("items") {
            "array"
        } else {
            "any"
        }
    });

    match ty {
        "string" => {
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::String);
            Ok(id)
        }
        "integer" => {
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Integer);
            Ok(id)
        }
        "number" => {
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Number);
            Ok(id)
        }
        "boolean" => {
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Boolean);
            Ok(id)
        }
        "null" => {
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Null);
            Ok(id)
        }
        "array" => {
            let items = match obj.get("items") {
                Some(it) => compile_node(it, defs, refs, nodes, depth + 1)?,
                None => 0,
            };
            let min_items = obj
                .get("minItems")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let max_items = obj
                .get("maxItems")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Array {
                items,
                min_items,
                max_items,
            });
            Ok(id)
        }
        "object" => {
            let mut props = Vec::new();
            let mut name_to_idx: HashMap<String, usize> = HashMap::new();
            if let Some(pm) = obj.get("properties").and_then(|v| v.as_object()) {
                for (k, v) in pm {
                    let vnode = compile_node(v, defs, refs, nodes, depth + 1)?;
                    let quoted = serde_json::to_vec(k).unwrap_or_else(|_| format!("\"{k}\"").into_bytes());
                    let idx = props.len();
                    name_to_idx.insert(k.clone(), idx);
                    props.push((k.clone(), vnode, quoted));
                }
            }
            let declared = props.len();
            let mut required_mask: u64 = 0;
            if let Some(req_arr) = obj.get("required").and_then(|v| v.as_array()) {
                for r in req_arr {
                    if let Some(name) = r.as_str() {
                        if let Some(&idx) = name_to_idx.get(name) {
                            if idx < 64 {
                                required_mask |= 1u64 << idx;
                            }
                        } else {
                            // Required property not listed in `properties`: synthesize Any entry
                            let idx = props.len();
                            let quoted = serde_json::to_vec(name)
                                .unwrap_or_else(|_| format!("\"{name}\"").into_bytes());
                            name_to_idx.insert(name.to_string(), idx);
                            props.push((name.to_string(), 0, quoted));
                            if idx < 64 {
                                required_mask |= 1u64 << idx;
                            }
                        }
                    }
                }
            }
            let additional = match obj.get("additionalProperties") {
                Some(Value::Bool(false)) => AdditionalProps::False,
                Some(Value::Bool(true)) | None => AdditionalProps::True,
                Some(sub @ Value::Object(_)) => {
                    AdditionalProps::Schema(compile_node(sub, defs, refs, nodes, depth + 1)?)
                }
                Some(_) => AdditionalProps::True,
            };
            // Keys added only to track "required" still follow additionalProperties.
            if let AdditionalProps::Schema(id) = additional {
                for (_, value_node, _) in &mut props[declared..] {
                    *value_node = id;
                }
            }
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Object {
                // Derive indices after any reordering of properties.
                required_high: if props.len() > 64 {
                    let names: std::collections::HashSet<_> = obj.get("required")
                        .and_then(Value::as_array).into_iter().flatten()
                        .filter_map(Value::as_str).collect();
                    props.iter().enumerate().skip(64)
                        .filter_map(|(i, p)| names.contains(p.0.as_str()).then_some(i)).collect()
                } else {
                    Vec::new()
                },
                key_order: if matches!(additional, AdditionalProps::False) {
                    let mut order: Vec<_> = (0..props.len()).collect();
                    order.sort_unstable_by_key(|&i| &props[i].2);
                    order
                } else {
                    Vec::new()
                },
                props,
                required_mask,
                required_groups: groups.unwrap_or_default(),
                additional,
            });
            Ok(id)
        }
        _ => Ok(0),
    }
}

/// Parse OpenAI Chat Completions `response_format` or OpenAI Responses `text.format`.
pub fn parse_response_format(root: &Map<String, Value>) -> Result<Option<Arc<CompiledSchema>>, String> {
    let primary = root.get("response_format");
    let fmt_val = primary.filter(|v| !v.is_null()).or_else(|| {
        root.get("text")
            .and_then(|t| t.as_object())
            .and_then(|tm| tm.get("format"))
    });
    let Some(val) = fmt_val else {
        return Ok(None);
    };
    // An explicit null used to hide even unsupported formats. Keep those requests accepted.
    match parse_format(val) {
        Err(_) if primary.is_some_and(Value::is_null) => Ok(None),
        result => result,
    }
}

fn parse_format(val: &Value) -> Result<Option<Arc<CompiledSchema>>, String> {
    if val.is_null() {
        return Ok(None);
    }
    let Some(obj) = val.as_object() else {
        return Err("response_format must be a JSON object".to_string());
    };
    let ty = obj.get("type").and_then(|v| v.as_str()).unwrap_or("text");
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(CompiledSchema::json_object())),
        "json_schema" => {
            let schema_val = obj
                .get("json_schema")
                .and_then(|js| js.as_object())
                .and_then(|jsm| jsm.get("schema"))
                .or_else(|| obj.get("schema"));
            let Some(schema) = schema_val else {
                return Err("response_format type 'json_schema' requires a 'schema' object".to_string());
            };
            Ok(Some(CompiledSchema::compile(schema)?))
        }
        other => Err(format!("unsupported response_format.type '{other}'")),
    }
}

// ============================================================================
// Byte-level Pushdown State Machine
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NumStage {
    AfterMinus,
    AfterZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Frame {
    /// Expect a JSON value matching `node_id` (skips leading JSON whitespace).
    Value(u32),
    /// Inside a JSON string body (opening `"` already consumed).
    StringBody {
        escaped: bool,
        unicode_rem: u8,
    },
    /// Inside a JSON number (`is_int == true` forbids `.` and `e`/`E`).
    Number {
        is_int: bool,
        stage: NumStage,
    },
    /// Remaining sorted enum literals with the same prefix of length pos.
    EnumPrefix {
        node_id: u32,
        start: usize,
        end: usize,
        pos: usize,
    },
    /// Matching a boolean or null literal.
    Literal {
        node_id: u32,
        lit_idx: u16,
        pos: u16,
    },
    /// Inside an object, waiting for either `}` or next `"key"` (or `,` first if `need_comma`).
    ObjectNext {
        node_id: u32,
        seen_mask: u64,
        need_comma: bool,
        /// A `,` was just read: a key must follow, `}` would be a trailing comma.
        after_comma: bool,
    },
    /// Matching a fixed property key (`additionalProperties: false`, opening `"` already consumed).
    /// All matching spellings form a contiguous range in key_order.
    ObjectFixedKey {
        node_id: u32,
        seen_mask: u64,
        start: usize,
        end: usize,
        pos: usize,
    },
    /// Matching an open property key (`additionalProperties != false`, opening `"` already consumed).
    ObjectFreeKey {
        node_id: u32,
        seen_mask: u64,
        escaped: bool,
        unicode_rem: u8,
        limit: usize, // longest possible JSON spelling of a declared name
        buf: Vec<u8>,
    },
    /// Waiting for `:` after an object property key, then pushing `Value(val_node)`.
    ObjectColon {
        node_id: u32,
        seen_mask: u64,
        val_node: u32,
    },
    /// Inside an array, waiting for `]` or next element (or `,` first if `need_comma`).
    ArrayNext {
        node_id: u32,
        count: u32,
        need_comma: bool,
    },
    /// Top-level JSON value complete; only trailing JSON whitespace is valid.
    Done,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Branch {
    stack: Vec<Frame>,
    // Extra words for each open object, with word 1 at the end. The schema
    // fixes the length of each slice. Narrow objects add nothing to it.
    high: Vec<u64>,
}

fn extra_words(fields: usize) -> usize {
    fields.saturating_sub(1) / 64
}

fn seen(low: u64, high: &[u64], i: usize) -> bool {
    let word = if i < 64 { low } else { high[high.len() - i / 64] };
    word & (1 << (i % 64)) != 0
}

fn mark_high(high: &mut [u64], i: usize) -> bool {
    let word = &mut high[high.len() - i / 64];
    let bit = 1 << (i % 64);
    let fresh = *word & bit == 0;
    *word |= bit;
    fresh
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn is_hex(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

fn literal_bytes<'a>(schema: &'a CompiledSchema, node_id: u32, lit_idx: u16) -> &'a [u8] {
    match &schema.nodes[node_id as usize] {
        SchemaNode::Boolean => if lit_idx == 0 { b"true" } else { b"false" },
        SchemaNode::Null => b"null",
        SchemaNode::Any => match lit_idx {
            0 => b"true",
            1 => b"false",
            _ => b"null",
        },
        _ => b"",
    }
}

/// Complete the value on top of `stack` and advance the parent container (or transition to `Done`).
fn complete_value(stack: &mut Vec<Frame>) {
    stack.pop();
    if stack.is_empty() {
        stack.push(Frame::Done);
    }
}

fn push_unique(out: &mut Vec<Branch>, b: Branch) {
    if out.len() >= MAX_ACTIVE_BRANCHES {
        return;
    }
    if !out.contains(&b) {
        out.push(b);
    }
}

// Keep shared prefixes in one branch so large enums don't exhaust the union budget.
fn step_enum(
    br: &Branch,
    node_id: u32,
    lits: &[Vec<u8>],
    offset: usize,
    pos: usize,
    b: u8,
    out: &mut Vec<Branch>,
) {
    let mut start = lits.partition_point(|lit| lit[pos] < b);
    let end = lits.partition_point(|lit| lit[pos] <= b);
    // An exact match sorts first. Longer matches may still follow, e.g. 1 and 10.
    if start < end && lits[start].len() == pos + 1 {
        let mut next = br.clone();
        complete_value(&mut next.stack);
        push_unique(out, next);
        start += 1;
    }
    if start < end {
        let mut next = br.clone();
        *next.stack.last_mut().unwrap() = Frame::EnumPrefix {
            node_id,
            start: offset + start,
            end: offset + end,
            pos: pos + 1,
        };
        push_unique(out, next);
    }
}

/// Advance a single branch by 1 byte, appending all valid successor branches to `out`.
fn step_branch(schema: &CompiledSchema, br: &Branch, b: u8, out: &mut Vec<Branch>) {
    let Some(top) = br.stack.last() else {
        return;
    };
    match top {
        Frame::Done => {
            if is_ws(b) {
                push_unique(out, br.clone());
            }
        }
        Frame::Value(node_id) => {
            if is_ws(b) {
                push_unique(out, br.clone());
                return;
            }
            if br.stack.len() >= MAX_DEPTH {
                return;
            }
            step_value_start(schema, br, *node_id, b, out);
        }
        Frame::StringBody {
            escaped,
            unicode_rem,
        } => {
            let mut next = br.clone();
            if *unicode_rem > 0 {
                if !is_hex(b) {
                    return;
                }
                *next.stack.last_mut().unwrap() = Frame::StringBody {
                    escaped: false,
                    unicode_rem: unicode_rem - 1,
                };
                push_unique(out, next);
            } else if *escaped {
                match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        *next.stack.last_mut().unwrap() = Frame::StringBody {
                            escaped: false,
                            unicode_rem: 0,
                        };
                        push_unique(out, next);
                    }
                    b'u' => {
                        *next.stack.last_mut().unwrap() = Frame::StringBody {
                            escaped: false,
                            unicode_rem: 4,
                        };
                        push_unique(out, next);
                    }
                    _ => {}
                }
            } else if b == b'"' {
                complete_value(&mut next.stack);
                push_unique(out, next);
            } else if b == b'\\' {
                *next.stack.last_mut().unwrap() = Frame::StringBody {
                    escaped: true,
                    unicode_rem: 0,
                };
                push_unique(out, next);
            } else if b >= 0x20 {
                push_unique(out, next);
            }
        }
        Frame::Number { is_int, stage } => {
            let is_int = *is_int;
            let stage = *stage;
            // First check if `b` continues the number
            let next_stage = match stage {
                NumStage::AfterMinus => {
                    if b == b'0' {
                        Some(NumStage::AfterZero)
                    } else if (b'1'..=b'9').contains(&b) {
                        Some(NumStage::IntDigits)
                    } else {
                        None
                    }
                }
                NumStage::AfterZero => {
                    if !is_int && b == b'.' {
                        Some(NumStage::AfterDot)
                    } else if !is_int && (b == b'e' || b == b'E') {
                        Some(NumStage::AfterExp)
                    } else {
                        None
                    }
                }
                NumStage::IntDigits => {
                    if b.is_ascii_digit() {
                        Some(NumStage::IntDigits)
                    } else if !is_int && b == b'.' {
                        Some(NumStage::AfterDot)
                    } else if !is_int && (b == b'e' || b == b'E') {
                        Some(NumStage::AfterExp)
                    } else {
                        None
                    }
                }
                NumStage::AfterDot => {
                    if b.is_ascii_digit() {
                        Some(NumStage::FracDigits)
                    } else {
                        None
                    }
                }
                NumStage::FracDigits => {
                    if b.is_ascii_digit() {
                        Some(NumStage::FracDigits)
                    } else if b == b'e' || b == b'E' {
                        Some(NumStage::AfterExp)
                    } else {
                        None
                    }
                }
                NumStage::AfterExp => {
                    if b == b'+' || b == b'-' {
                        Some(NumStage::AfterExpSign)
                    } else if b.is_ascii_digit() {
                        Some(NumStage::ExpDigits)
                    } else {
                        None
                    }
                }
                NumStage::AfterExpSign | NumStage::ExpDigits => {
                    if b.is_ascii_digit() {
                        Some(NumStage::ExpDigits)
                    } else {
                        None
                    }
                }
            };
            if let Some(ns) = next_stage {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Number { is_int, stage: ns };
                push_unique(out, next);
            }
            // If current stage is a complete number, `b` may also terminate the number and feed parent!
            let can_end = matches!(
                stage,
                NumStage::AfterZero | NumStage::IntDigits | NumStage::FracDigits | NumStage::ExpDigits
            );
            if can_end && (is_ws(b) || b == b',' || b == b'}' || b == b']') {
                let mut ended = br.clone();
                complete_value(&mut ended.stack);
                step_branch(schema, &ended, b, out);
            }
        }
        Frame::EnumPrefix { node_id, start, end, pos } => {
            if let SchemaNode::Enum(lits) = &schema.nodes[*node_id as usize] {
                step_enum(br, *node_id, &lits[*start..*end], *start, *pos, b, out);
            }
        }
        Frame::Literal {
            node_id,
            lit_idx,
            pos,
        } => {
            let target = literal_bytes(schema, *node_id, *lit_idx);
            let p = *pos as usize;
            if p < target.len() && target[p] == b {
                let mut next = br.clone();
                if p + 1 == target.len() {
                    complete_value(&mut next.stack);
                } else {
                    *next.stack.last_mut().unwrap() = Frame::Literal {
                        node_id: *node_id,
                        lit_idx: *lit_idx,
                        pos: pos + 1,
                    };
                }
                push_unique(out, next);
            }
        }
        Frame::ObjectNext {
            node_id,
            seen_mask,
            need_comma,
            after_comma,
        } => {
            if is_ws(b) {
                push_unique(out, br.clone());
                return;
            }
            let (props, req_mask, required_high, groups, additional) = match &schema.nodes[*node_id as usize] {
                SchemaNode::Object {
                    props,
                    required_mask,
                    required_high,
                    required_groups,
                    additional,
                    ..
                } => (props.as_slice(), *required_mask, required_high.as_slice(), required_groups.as_slice(), additional),
                SchemaNode::Any => (&[][..], 0u64, &[][..], &[][..], &AdditionalProps::True),
                _ => return,
            };
            if b == b'}' {
                if !*after_comma && (*seen_mask & req_mask) == req_mask
                    && required_high.iter().all(|&i| seen(*seen_mask, &br.high, i))
                    && (groups.is_empty() || groups.iter().any(|keys| {
                        keys.iter().all(|&i| seen(*seen_mask, &br.high, i))
                    }))
                {
                    let mut next = br.clone();
                    next.high.truncate(br.high.len() - extra_words(props.len()));
                    complete_value(&mut next.stack);
                    push_unique(out, next);
                }
                return;
            }
            if *need_comma {
                if b == b',' {
                    // Only allow comma if at least one more property can be added
                    let can_add = match additional {
                        AdditionalProps::False => {
                            let all_mask = if props.len() >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << props.len()) - 1
                            };
                            (*seen_mask & all_mask) != all_mask
                                || (64..props.len()).any(|i| !seen(*seen_mask, &br.high, i))
                        }
                        AdditionalProps::True | AdditionalProps::Schema(_) => true,
                    };
                    if can_add {
                        let mut next = br.clone();
                        *next.stack.last_mut().unwrap() = Frame::ObjectNext {
                            node_id: *node_id,
                            seen_mask: *seen_mask,
                            need_comma: false,
                            after_comma: true,
                        };
                        push_unique(out, next);
                    }
                }
                return;
            }
            if b == b'"' {
                match additional {
                    AdditionalProps::False => {
                        if !props.is_empty() {
                            let mut next = br.clone();
                            *next.stack.last_mut().unwrap() = Frame::ObjectFixedKey {
                                node_id: *node_id,
                                seen_mask: *seen_mask,
                                start: 0,
                                end: props.len(),
                                pos: 1,
                            };
                            push_unique(out, next);
                        }
                    }
                    AdditionalProps::True | AdditionalProps::Schema(_) => {
                        let mut next = br.clone();
                        *next.stack.last_mut().unwrap() = Frame::ObjectFreeKey {
                            node_id: *node_id,
                            seen_mask: *seen_mask,
                            escaped: false,
                            unicode_rem: 0,
                            limit: props.iter().map(|p| 6 * p.0.len() + 2).max().unwrap_or(0),
                            buf: vec![b'"'],
                        };
                        push_unique(out, next);
                    }
                }
            }
        }
        Frame::ObjectFixedKey {
            node_id,
            seen_mask,
            start,
            end,
            pos,
        } => {
            let SchemaNode::Object { props, key_order, .. } = &schema.nodes[*node_id as usize] else {
                return;
            };
            let keys = &key_order[*start..*end];
            let lo = keys.partition_point(|&i| props[i].2[*pos] < b);
            let hi = lo + keys[lo..].partition_point(|&i| props[i].2[*pos] == b);
            let Some(&i) = keys[lo..hi].iter().find(|&&i| !seen(*seen_mask, &br.high, i)) else {
                return;
            };
            let mut next = br.clone();
            // A complete quoted key cannot be a prefix of another quoted key.
            *next.stack.last_mut().unwrap() = if *pos + 1 == props[i].2.len() {
                let mut low = *seen_mask;
                if i < 64 {
                    low |= 1u64 << i;
                } else {
                    mark_high(&mut next.high, i);
                }
                Frame::ObjectColon { node_id: *node_id, seen_mask: low, val_node: props[i].1 }
            } else {
                Frame::ObjectFixedKey {
                    node_id: *node_id,
                    seen_mask: *seen_mask,
                    start: start + lo,
                    end: start + hi,
                    pos: pos + 1,
                }
            };
            push_unique(out, next);
        }
        Frame::ObjectFreeKey { node_id, seen_mask, .. } => {
            let mut next = br.clone();
            let Frame::ObjectFreeKey { escaped, unicode_rem, limit, buf, .. } =
                next.stack.last_mut().unwrap() else { unreachable!() };
            if buf.len() < *limit {
                buf.push(b);
            }
            if *unicode_rem > 0 {
                if !is_hex(b) {
                    return;
                }
                *unicode_rem -= 1;
            } else if *escaped {
                *escaped = false;
                match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => *unicode_rem = 4,
                    _ => return,
                }
            } else if b == b'"' {
                let (mut new_seen, mut val_node) = (*seen_mask, 0u32);
                if let SchemaNode::Object { props, additional, .. } = &schema.nodes[*node_id as usize] {
                    if let AdditionalProps::Schema(sn) = additional {
                        val_node = *sn;
                    }
                    let decoded = if buf.contains(&b'\\') {
                        serde_json::from_slice::<String>(buf).ok()
                    } else {
                        None
                    };
                    for (idx, (name, vn, quoted)) in props.iter().enumerate() {
                        if quoted == buf || decoded.as_ref() == Some(name) {
                            if idx < 64 {
                                if new_seen & (1u64 << idx) != 0 {
                                    return;
                                }
                                new_seen |= 1u64 << idx;
                            } else if !mark_high(&mut next.high, idx) {
                                return;
                            }
                            val_node = *vn;
                            break;
                        }
                    }
                }
                *next.stack.last_mut().unwrap() = Frame::ObjectColon {
                    node_id: *node_id,
                    seen_mask: new_seen,
                    val_node,
                };
            } else if b == b'\\' {
                *escaped = true;
            } else if b < 0x20 {
                return;
            }
            push_unique(out, next);
        }
        Frame::ObjectColon {
            node_id,
            seen_mask,
            val_node,
        } => {
            if is_ws(b) {
                push_unique(out, br.clone());
            } else if b == b':' {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::ObjectNext {
                    node_id: *node_id,
                    seen_mask: *seen_mask,
                    need_comma: true,
                    after_comma: false,
                };
                next.stack.push(Frame::Value(*val_node));
                push_unique(out, next);
            }
        }
        Frame::ArrayNext {
            node_id,
            count,
            need_comma,
        } => {
            if is_ws(b) {
                push_unique(out, br.clone());
                return;
            }
            let (items_node, min_items, max_items) = match &schema.nodes[*node_id as usize] {
                SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                } => (*items, *min_items, *max_items),
                SchemaNode::Any => (0u32, 0usize, None),
                _ => return,
            };
            if b == b']' {
                // Right after a `,` (elements seen, no comma due) a value must follow.
                if (*need_comma || *count == 0) && (*count as usize) >= min_items {
                    let mut next = br.clone();
                    complete_value(&mut next.stack);
                    push_unique(out, next);
                }
                return;
            }
            if *need_comma {
                if b == b',' {
                    if max_items.map_or(true, |mx| (*count as usize) < mx) {
                        let mut next = br.clone();
                        *next.stack.last_mut().unwrap() = Frame::ArrayNext {
                            node_id: *node_id,
                            count: *count,
                            need_comma: false,
                        };
                        push_unique(out, next);
                    }
                }
                return;
            }
            if max_items.map_or(true, |mx| (*count as usize) < mx) {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::ArrayNext {
                    node_id: *node_id,
                    count: count.saturating_add(1),
                    need_comma: true,
                };
                next.stack.push(Frame::Value(items_node));
                step_branch(schema, &next, b, out);
            }
        }
    }
}

fn step_value_start(
    schema: &CompiledSchema,
    br: &Branch,
    node_id: u32,
    b: u8,
    out: &mut Vec<Branch>,
) {
    match &schema.nodes[node_id as usize] {
        SchemaNode::Any => match b {
            b'{' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::ObjectNext {
                    node_id,
                    seen_mask: 0,
                    need_comma: false,
                    after_comma: false,
                };
                push_unique(out, next);
            }
            b'[' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::ArrayNext {
                    node_id,
                    count: 0,
                    need_comma: false,
                };
                push_unique(out, next);
            }
            b'"' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::StringBody {
                    escaped: false,
                    unicode_rem: 0,
                };
                push_unique(out, next);
            }
            b'-' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Number {
                    is_int: false,
                    stage: NumStage::AfterMinus,
                };
                push_unique(out, next);
            }
            b'0' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Number {
                    is_int: false,
                    stage: NumStage::AfterZero,
                };
                push_unique(out, next);
            }
            b'1'..=b'9' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Number {
                    is_int: false,
                    stage: NumStage::IntDigits,
                };
                push_unique(out, next);
            }
            b't' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Literal {
                    node_id,
                    lit_idx: 0,
                    pos: 1,
                };
                push_unique(out, next);
            }
            b'f' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Literal {
                    node_id,
                    lit_idx: 1,
                    pos: 1,
                };
                push_unique(out, next);
            }
            b'n' => {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Literal {
                    node_id,
                    lit_idx: 2,
                    pos: 1,
                };
                push_unique(out, next);
            }
            _ => {}
        },
        SchemaNode::Object { props, .. } => {
            if b == b'{' {
                let mut next = br.clone();
                next.high.resize(br.high.len() + extra_words(props.len()), 0);
                *next.stack.last_mut().unwrap() = Frame::ObjectNext {
                    node_id,
                    seen_mask: 0,
                    need_comma: false,
                    after_comma: false,
                };
                push_unique(out, next);
            }
        }
        SchemaNode::Array { .. } => {
            if b == b'[' {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::ArrayNext {
                    node_id,
                    count: 0,
                    need_comma: false,
                };
                push_unique(out, next);
            }
        }
        SchemaNode::String => {
            if b == b'"' {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::StringBody {
                    escaped: false,
                    unicode_rem: 0,
                };
                push_unique(out, next);
            }
        }
        SchemaNode::Integer | SchemaNode::Number => {
            let is_int = matches!(schema.nodes[node_id as usize], SchemaNode::Integer);
            let stage = match b {
                b'-' => Some(NumStage::AfterMinus),
                b'0' => Some(NumStage::AfterZero),
                b'1'..=b'9' => Some(NumStage::IntDigits),
                _ => None,
            };
            if let Some(st) = stage {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Number { is_int, stage: st };
                push_unique(out, next);
            }
        }
        SchemaNode::Boolean => {
            if b == b't' || b == b'f' {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Literal {
                    node_id,
                    lit_idx: if b == b't' { 0 } else { 1 },
                    pos: 1,
                };
                push_unique(out, next);
            }
        }
        SchemaNode::Null => {
            if b == b'n' {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::Literal {
                    node_id,
                    lit_idx: 0,
                    pos: 1,
                };
                push_unique(out, next);
            }
        }
        SchemaNode::Enum(lits) => step_enum(br, node_id, lits, 0, 0, b, out),
        SchemaNode::AnyOf(subs) => {
            // One level deep: `flatten_unions` left no `AnyOf` among them.
            for &sub_id in subs {
                step_value_start(schema, br, sub_id, b, out);
            }
        }
    }
}

// Whitespace outside quotes is shared by all schema branches. A token can
// cross a quote, and CRLF or an escape can span two tokens.
#[derive(Clone, Copy, Debug, Default)]
struct Whitespace {
    length: u16,
    lines: u8,
    indent: usize,
    depth: usize,
    cr: bool,
    quoted: bool,
    escaped: bool,
}

impl Whitespace {
    fn advance(&mut self, b: u8) -> bool {
        if self.quoted {
            if !self.escaped && b == b'"' {
                self.quoted = false;
            }
            self.escaped = !self.escaped && b == b'\\';
        } else if is_ws(b) {
            let new_line = b == b'\r' || (b == b'\n' && !self.cr);
            if self.length == 256 {
                return false;
            }
            // After a blank line only the next line's indentation may follow.
            if self.lines == 2 && !(self.cr && b == b'\n') {
                if new_line || self.indent == 8 * self.depth {
                    return false;
                }
                self.indent += 1;
            }
            self.length += 1;
            self.lines += u8::from(new_line);
            self.cr = b == b'\r';
        } else {
            self.restart();
            self.quoted = b == b'"';
            match b {
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => self.depth = self.depth.saturating_sub(1),
                _ => {}
            }
        }
        true
    }

    fn restart(&mut self) {
        self.length = 0;
        self.lines = 0;
        self.indent = 0;
        self.cr = false;
    }

    fn allows_prefix(mut self, bytes: &[u8]) -> bool {
        bytes.iter().take_while(|&&b| is_ws(b)).all(|&b| self.advance(b))
    }
}

/// Active JSON Schema FSM runner (holds current NFA branch set).
#[derive(Clone, Debug)]
pub struct JsonFsm {
    schema: Arc<CompiledSchema>,
    branches: Vec<Branch>,
    whitespace: Whitespace,
}

impl JsonFsm {
    pub fn new(schema: Arc<CompiledSchema>) -> Self {
        let init = Branch {
            stack: vec![Frame::Value(schema.root)],
            high: Vec::new(),
        };
        Self {
            schema,
            branches: vec![init],
            whitespace: Whitespace::default(),
        }
    }

    pub fn schema(&self) -> &Arc<CompiledSchema> {
        &self.schema
    }

    /// Returns true iff the current state accepts EOS (a complete valid JSON value).
    pub fn is_accepting(&self) -> bool {
        self.branches.iter().any(|br| {
            matches!(br.stack.as_slice(), [Frame::Done])
                || matches!(
                    br.stack.as_slice(),
                    [Frame::Number {
                        stage: NumStage::AfterZero
                            | NumStage::IntDigits
                            | NumStage::FracDigits
                            | NumStage::ExpDigits,
                        ..
                    }]
                )
        })
    }

    /// Advance by a single byte; returns false if no valid branch survives (state unchanged on false).
    pub fn advance_byte(&mut self, b: u8) -> bool {
        let mut next = Vec::new();
        for br in &self.branches {
            step_branch(&self.schema, br, b, &mut next);
        }
        if next.is_empty() || !self.whitespace.advance(b) {
            return false;
        }
        self.branches = next;
        true
    }

    /// Advance by a slice of bytes; returns false if invalid (atomic: state unchanged on false).
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        let Some((branches, whitespace)) = self.probe(bytes) else {
            return false;
        };
        self.branches = branches;
        self.whitespace = whitespace;
        true
    }

    /// Side-effect-free probe checking whether `bytes` is a valid continuation from the current state.
    pub fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        !bytes.is_empty() && self.probe(bytes).is_some()
    }

    fn probe(&self, bytes: &[u8]) -> Option<(Vec<Branch>, Whitespace)> {
        let mut whitespace = self.whitespace;
        let Some((&first, rest)) = bytes.split_first() else {
            return Some((self.branches.clone(), whitespace));
        };
        let mut cur = Vec::new();
        for br in &self.branches {
            step_branch(&self.schema, br, first, &mut cur);
        }
        if cur.is_empty() || !whitespace.advance(first) {
            return None;
        }
        let mut nxt = Vec::new();
        for &b in rest {
            nxt.clear();
            for br in &cur {
                step_branch(&self.schema, br, b, &mut nxt);
            }
            if nxt.is_empty() || !whitespace.advance(b) {
                return None;
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        Some((cur, whitespace))
    }

    /// Stable 64-bit FNV-1a hash of `(schema.fingerprint, branches)` for the 256-slot bitmask LRU.
    pub fn state_hash(&self) -> u64 {
        let mut h = 14695981039346656037u64;
        fnv1a_u64(&mut h, self.schema.fingerprint);
        fnv1a_u64(&mut h, self.branches.len() as u64);
        for br in &self.branches {
            fnv1a_u64(&mut h, br.stack.len() as u64);
            fnv1a_u64(&mut h, br.high.len() as u64);
            for &word in &br.high {
                fnv1a_u64(&mut h, word);
            }
            for fr in &br.stack {
                match fr {
                    Frame::Value(id) => {
                        fnv1a_u64(&mut h, 1);
                        fnv1a_u64(&mut h, *id as u64);
                    }
                    Frame::StringBody {
                        escaped,
                        unicode_rem,
                    } => {
                        fnv1a_u64(&mut h, 2);
                        fnv1a_u64(&mut h, ((*escaped as u64) << 8) | (*unicode_rem as u64));
                    }
                    Frame::Number { is_int, stage } => {
                        fnv1a_u64(&mut h, 3);
                        fnv1a_u64(&mut h, ((*is_int as u64) << 8) | (*stage as u64));
                    }
                    Frame::EnumPrefix { node_id, start, end, pos } => {
                        fnv1a_u64(&mut h, 11);
                        fnv1a_u64(&mut h, *node_id as u64);
                        fnv1a_u64(&mut h, *start as u64);
                        fnv1a_u64(&mut h, *end as u64);
                        fnv1a_u64(&mut h, *pos as u64);
                    }
                    Frame::Literal {
                        node_id,
                        lit_idx,
                        pos,
                    } => {
                        fnv1a_u64(&mut h, 4);
                        fnv1a_u64(
                            &mut h,
                            ((*node_id as u64) << 32) | ((*lit_idx as u64) << 16) | (*pos as u64),
                        );
                    }
                    Frame::ObjectNext {
                        node_id,
                        seen_mask,
                        need_comma,
                        after_comma,
                    } => {
                        fnv1a_u64(&mut h, 5);
                        fnv1a_u64(
                            &mut h,
                            ((*node_id as u64) << 2) | ((*after_comma as u64) << 1) | (*need_comma as u64),
                        );
                        fnv1a_u64(&mut h, *seen_mask);
                    }
                    Frame::ObjectFixedKey {
                        node_id,
                        seen_mask,
                        start,
                        end,
                        pos,
                    } => {
                        fnv1a_u64(&mut h, 6);
                        fnv1a_u64(&mut h, *node_id as u64);
                        fnv1a_u64(&mut h, *pos as u64);
                        fnv1a_u64(&mut h, *seen_mask);
                        fnv1a_u64(&mut h, *start as u64);
                        fnv1a_u64(&mut h, *end as u64);
                    }
                    Frame::ObjectFreeKey {
                        node_id,
                        seen_mask,
                        escaped,
                        unicode_rem,
                        buf,
                        ..
                    } => {
                        fnv1a_u64(&mut h, 7);
                        fnv1a_u64(&mut h, *node_id as u64);
                        fnv1a_u64(&mut h, *seen_mask);
                        fnv1a_u64(&mut h, ((*escaped as u64) << 8) | (*unicode_rem as u64));
                        for &byte in buf {
                            h ^= byte as u64;
                            h = h.wrapping_mul(1099511628211u64);
                        }
                    }
                    Frame::ObjectColon {
                        node_id,
                        seen_mask,
                        val_node,
                    } => {
                        fnv1a_u64(&mut h, 8);
                        fnv1a_u64(&mut h, ((*node_id as u64) << 32) | (*val_node as u64));
                        fnv1a_u64(&mut h, *seen_mask);
                    }
                    Frame::ArrayNext {
                        node_id,
                        count,
                        need_comma,
                    } => {
                        fnv1a_u64(&mut h, 9);
                        fnv1a_u64(
                            &mut h,
                            ((*node_id as u64) << 33) | ((*count as u64) << 1) | (*need_comma as u64),
                        );
                    }
                    Frame::Done => {
                        fnv1a_u64(&mut h, 10);
                    }
                }
            }
        }
        h
    }

    /// Validate a complete string against this schema from the start state.
    pub fn validates_full(&self, text: &str) -> bool {
        let mut f = JsonFsm::new(Arc::clone(&self.schema));
        f.advance_bytes(text.as_bytes()) && f.is_accepting()
    }
}

#[inline]
fn fnv1a_u64(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(1099511628211u64);
    }
}

#[inline]
pub fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 14695981039346656037u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211u64);
    }
    h
}

// ============================================================================
// 256-Slot FNV-1a Bitmask LRU Cache + Thinking-Aware Constrained Decoder
// ============================================================================

struct LruSlot {
    key: u64,
    vocab_size: usize,
    tick: u64,
    bits: Arc<Vec<u64>>,
}

struct LruInner {
    slots: Vec<LruSlot>,
    tick: u64,
    hits: u64,
    misses: u64,
}

/// Thread-safe 256-slot FNV-1a vocabulary bitmask LRU cache shared across requests.
pub struct BitmaskLruCache {
    inner: Mutex<LruInner>,
}

impl Default for BitmaskLruCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BitmaskLruCache {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(LruInner {
                slots: Vec::with_capacity(BITMASK_LRU_SLOTS),
                tick: 0,
                hits: 0,
                misses: 0,
            }),
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        let g = self.inner.lock().unwrap();
        (g.hits, g.misses)
    }

    pub fn get_or_compute(
        &self,
        fsm: &JsonFsm,
        tok: &ModelTokenizer,
        vocab_size: usize,
    ) -> Arc<Vec<u64>> {
        // Keep the run length out of the cache key. Build the grammar mask
        // with a fresh run, then only leading whitespace can extend this one.
        let mut bits = self.grammar_mask(fsm, tok, vocab_size);
        if fsm.whitespace.length != 0 {
            for (word, allowed) in Arc::make_mut(&mut bits).iter_mut().enumerate() {
                let mut set = *allowed;
                while set != 0 {
                    let bit = set.trailing_zeros();
                    let id = (word * 64) as i32 + bit as i32;
                    if let Some((bytes, false)) = tok.token_bytes(id) {
                        if !fsm.whitespace.allows_prefix(bytes) {
                            *allowed &= !(1u64 << bit);
                        }
                    }
                    set &= set - 1;
                }
            }
        }
        bits
    }

    fn grammar_mask(&self, fsm: &JsonFsm, tok: &ModelTokenizer, vocab_size: usize) -> Arc<Vec<u64>> {
        let key = fsm.state_hash();
        {
            let mut g = self.inner.lock().unwrap();
            let next_tick = g.tick.wrapping_add(1);
            if let Some(slot) = g
                .slots
                .iter_mut()
                .find(|s| s.key == key && s.vocab_size == vocab_size)
            {
                slot.tick = next_tick;
                let res = Arc::clone(&slot.bits);
                g.tick = next_tick;
                g.hits += 1;
                return res;
            }
            g.misses += 1;
        }

        let mut start = fsm.clone();
        if start.whitespace.length != 0 {
            start.whitespace.restart();
        }
        let fsm = &start;
        let words = (vocab_size + 63) / 64;
        let mut bits = vec![0u64; words];
        let eos_id = tok.eos_token_id();
        let accept = fsm.is_accepting();
        let mut any_allowed = false;

        if accept && eos_id >= 0 && (eos_id as usize) < vocab_size {
            bits[(eos_id as usize) >> 6] |= 1u64 << ((eos_id as usize) & 63);
            any_allowed = true;
        }

        // Many tokens start with the same byte or a space. Remember
        // which bytes fail and which leave the entire branch set unchanged.
        #[derive(Clone, Copy)]
        enum Step { Reject, Unchanged, Advance }
        let mut steps = [None; 256];
        let mut next = Vec::new();
        let free_key = matches!(fsm.branches.as_slice(), [br] if matches!(
            br.stack.last(), Some(Frame::ObjectFreeKey { escaped: false, unicode_rem: 0, .. })
        ));
        let mut allows = |bytes: &[u8]| {
            // Open keys collect their bytes, but plain text can neither
            // close a key nor start an escape. Actual generation still feeds every byte.
            if free_key && bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
                return true;
            }
            for (i, &b) in bytes.iter().enumerate() {
                let step = steps[b as usize].get_or_insert_with(|| {
                    next.clear();
                    for br in &fsm.branches {
                        step_branch(&fsm.schema, br, b, &mut next);
                    }
                    if next.is_empty() {
                        Step::Reject
                    } else if next == fsm.branches {
                        Step::Unchanged
                    } else {
                        Step::Advance
                    }
                });
                match step {
                    Step::Reject => return false,
                    Step::Unchanged => continue,
                    Step::Advance => return fsm.can_advance_bytes(&bytes[i..]),
                }
            }
            true
        };

        for id in 0..vocab_size {
            let Some((bytes, is_special)) = tok.token_bytes(id as i32) else {
                continue;
            };
            // Reject a long prefix before probing branches. A blank can
            // leave all branches unchanged while still spending the budget.
            if is_special || bytes.is_empty() || !fsm.whitespace.allows_prefix(bytes) {
                continue;
            }
            if allows(bytes) {
                bits[id >> 6] |= 1u64 << (id & 63);
                any_allowed = true;
            }
        }

        if !any_allowed && eos_id >= 0 && (eos_id as usize) < vocab_size {
            bits[(eos_id as usize) >> 6] |= 1u64 << ((eos_id as usize) & 63);
        }

        let arc = Arc::new(bits);
        {
            let mut g = self.inner.lock().unwrap();
            g.tick = g.tick.wrapping_add(1);
            let tick = g.tick;
            if let Some(slot) = g
                .slots
                .iter_mut()
                .find(|s| s.key == key && s.vocab_size == vocab_size)
            {
                slot.tick = tick;
                slot.bits = Arc::clone(&arc);
            } else if g.slots.len() < BITMASK_LRU_SLOTS {
                g.slots.push(LruSlot {
                    key,
                    vocab_size,
                    tick,
                    bits: Arc::clone(&arc),
                });
            } else if let Some((evict_idx, _)) =
                g.slots.iter().enumerate().min_by_key(|(_, s)| s.tick)
            {
                g.slots[evict_idx] = LruSlot {
                    key,
                    vocab_size,
                    tick,
                    bits: Arc::clone(&arc),
                };
            }
        }
        arc
    }
}

/// Per-request constrained decoding controller invoked from the engine's C logit-mask callback.
pub struct ConstrainedMasker {
    tokenizer: Arc<ModelTokenizer>,
    cache: Arc<BitmaskLruCache>,
    fsm: JsonFsm,
    starts_in_thinking: bool,
    in_thinking: bool,
    think_end_id: Option<i32>,
    think_tail: String,
    consumed_tokens: usize,
    consumed_ids: Vec<i32>,
    tools_active: bool,
    reply: ReplyKind,
}

/// With tools, a reply is the constrained JSON or a tool call: which one shows in its first bytes.
enum ReplyKind {
    /// What was written so far (whitespace and part of `<｜DSML｜ calls>`).
    Undecided(Vec<u8>),
    Json,
    /// Inside the block of calls. The bytes are the start of a character that isn't complete yet.
    ToolCalls(Box<StreamingDsmlParser>, Vec<u8>),
    /// The block closed after at least one call: the reply is over.
    Called,
}

/// Can `reply` be, or become, a reply that opens a block of tool calls?
fn may_open_tool_calls(reply: &[u8]) -> bool {
    let head = reply.trim_ascii_start();
    let open = DSML_CALLS_OPEN.as_bytes();
    head.starts_with(open) || open.starts_with(head)
}

impl ConstrainedMasker {
    pub fn new(
        schema: Arc<CompiledSchema>,
        tokenizer: Arc<ModelTokenizer>,
        cache: Arc<BitmaskLruCache>,
        starts_in_thinking: bool,
    ) -> Self {
        let think_end_id = tokenizer.special_token_id("</think>");
        Self {
            tokenizer,
            cache,
            fsm: JsonFsm::new(schema),
            starts_in_thinking,
            in_thinking: starts_in_thinking,
            think_end_id,
            think_tail: String::new(),
            consumed_tokens: 0,
            consumed_ids: Vec::new(),
            tools_active: false,
            reply: ReplyKind::Json,
        }
    }

    /// Let the model answer with a tool call instead of the JSON.
    pub fn with_tools(mut self, tools_active: bool) -> Self {
        self.tools_active = tools_active;
        self.reply = self.new_reply();
        self
    }

    fn new_reply(&self) -> ReplyKind {
        if self.tools_active {
            ReplyKind::Undecided(Vec::new())
        } else {
            ReplyKind::Json
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        if let ReplyKind::Undecided(head) = &mut self.reply {
            head.extend_from_slice(bytes);
            if !may_open_tool_calls(head) {
                self.reply = ReplyKind::Json;
            } else if head.trim_ascii_start().starts_with(DSML_CALLS_OPEN.as_bytes()) {
                let head = std::mem::take(head);
                self.reply = ReplyKind::ToolCalls(Box::new(StreamingDsmlParser::new(false, true)), Vec::new());
                return self.feed(&head);
            }
        }
        let ReplyKind::ToolCalls(parser, rest) = &mut self.reply else {
            let _ = self.fsm.advance_bytes(bytes);
            return;
        };
        rest.extend_from_slice(bytes);
        let whole = match std::str::from_utf8(rest) {
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            _ => rest.len(),
        };
        let text = String::from_utf8_lossy(&rest[..whole]).into_owned();
        rest.drain(..whole);
        let mut events = Vec::new();
        parser.push(&text, &mut events);
        if !parser.in_prose() {
            return;
        }
        if parser.completed_tool_calls() > 0 {
            self.reply = ReplyKind::Called;
            return;
        }
        // A block without a call: the JSON is still to come.
        self.reply = ReplyKind::Json;
        self.fsm = JsonFsm::new(Arc::clone(self.fsm.schema()));
        for event in events {
            if let StreamEvent::TextDelta(after) = event {
                let _ = self.fsm.advance_bytes(after.as_bytes());
            }
        }
    }

    /// Synchronize FSM state with newly generated tokens and write allowed vocab bitset into `out_bits`.
    /// Returns `true` if logits should be masked (`false` while still inside `<think>` reasoning).
    pub fn fill_allowed_bitset(&mut self, generated: &[i32], vocab_size: usize, out_bits: &mut [u64]) -> bool {
        if generated.len() < self.consumed_tokens
            || self.consumed_ids.as_slice() != &generated[..self.consumed_tokens]
        {
            // Exact rollback / speculative divergence reset safety
            self.fsm = JsonFsm::new(Arc::clone(self.fsm.schema()));
            self.reply = self.new_reply();
            self.in_thinking = self.starts_in_thinking;
            self.consumed_tokens = 0;
            self.consumed_ids.clear();
            self.think_tail.clear();
        }
        while self.consumed_tokens < generated.len() {
            let tid = generated[self.consumed_tokens];
            self.consumed_tokens += 1;
            self.consumed_ids.push(tid);
            if self.in_thinking {
                if self.think_end_id == Some(tid) {
                    self.in_thinking = false;
                    self.think_tail.clear();
                } else if let Some((bytes, _)) = self.tokenizer.token_bytes(tid) {
                    if let Ok(s) = std::str::from_utf8(bytes) {
                        self.think_tail.push_str(s);
                        if let Some(idx) = self.think_tail.find("</think>") {
                            let after = self.think_tail[idx + "</think>".len()..].to_string();
                            self.in_thinking = false;
                            self.think_tail.clear();
                            if !after.is_empty() {
                                self.feed(after.as_bytes());
                            }
                        } else if self.think_tail.len() > 32 {
                            let keep = self.think_tail.len() - 16;
                            let drain_at = self.think_tail.ceil_char_boundary(keep);
                            self.think_tail.drain(..drain_at);
                        }
                    }
                }
            } else {
                let tok = Arc::clone(&self.tokenizer);
                if let Some((bytes, is_special)) = tok.token_bytes(tid) {
                    // `｜DSML｜` is a special token
                    if !bytes.is_empty() && (!is_special || matches!(self.reply, ReplyKind::Undecided(_) | ReplyKind::ToolCalls(..))) {
                        self.feed(bytes);
                    }
                }
            }
        }

        if self.in_thinking {
            return false; // Unrestricted while reasoning inside <think>...</think>
        }
        if matches!(self.reply, ReplyKind::ToolCalls(..)) {
            return false; // The schema is for the final answer, not for a tool call
        }
        if matches!(self.reply, ReplyKind::Called) {
            let eos = self.tokenizer.eos_token_id();
            out_bits.fill(0);
            let Some(word) = usize::try_from(eos).ok().and_then(|e| out_bits.get_mut(e >> 6)) else {
                return false;
            };
            *word = 1u64 << (eos & 63);
            return true;
        }

        let bits = self.cache.get_or_compute(&self.fsm, &self.tokenizer, vocab_size);
        let n = out_bits.len().min(bits.len());
        out_bits[..n].copy_from_slice(&bits[..n]);
        if let ReplyKind::Undecided(head) = &self.reply {
            if !head.trim_ascii_start().is_empty() {
                out_bits[..n].fill(0); // the opening tag has begun: finish it
            }
            let mut next = head.clone();
            for id in 0..vocab_size.min(n * 64) {
                if let Some((bytes, _)) = self.tokenizer.token_bytes(id as i32).filter(|(b, _)| !b.is_empty()) {
                    next.truncate(head.len());
                    next.extend_from_slice(bytes);
                    if !next.trim_ascii_start().is_empty() && may_open_tool_calls(&next) {
                        out_bits[id >> 6] |= 1u64 << (id & 63);
                    }
                }
            }
        }
        true
    }
}
