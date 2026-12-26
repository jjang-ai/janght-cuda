//! Clean-room zero-dependency Compiled JSON Schema Finite State Machine (FSM)
//! with 256-slot FNV-1a Vocabulary Bitmask LRU for guaranteed-valid structured
//! outputs (`response_format: json_object | json_schema`, Responses `text.format`).
//!
//! Supported JSON Schema features:
//! - `type`: `"object"`, `"array"`, `"string"`, `"integer"`, `"number"`, `"boolean"`, `"null"`,
//!   and union type arrays (e.g. `["string", "null"]`).
//! - `properties`, `required` (exact 64-bit `required_mask` / `seen_mask`),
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
        let mut nodes = vec![SchemaNode::Any];
        let defs = collect_defs(schema);
        let mut refs = Refs::default();
        let root = compile_node(schema, &defs, &mut refs, &mut nodes, 0)?;
        // Each `$ref` target is compiled once: a recursive schema becomes a cycle, not a tree.
        while let Some((target, id)) = refs.todo.pop() {
            let node = compile_node(&defs[&target], &defs, &mut refs, &mut nodes, 0)?;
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

fn collect_defs(root: &Value) -> HashMap<String, Value> {
    let mut defs = HashMap::new();
    if let Some(obj) = root.as_object() {
        for key in ["$defs", "definitions"] {
            if let Some(m) = obj.get(key).and_then(|v| v.as_object()) {
                for (k, v) in m {
                    defs.insert(format!("#/{key}/{k}"), v.clone());
                }
            }
        }
    }
    defs
}

/// The node of every `$ref` target met so far, and the targets still to compile.
#[derive(Default)]
struct Refs {
    ids: HashMap<String, u32>,
    todo: Vec<(String, u32)>,
}

fn compile_node(
    val: &Value,
    defs: &HashMap<String, Value>,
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
        for item in arr {
            let lit =
                serde_json::to_vec(item).map_err(|e| format!("invalid enum item in schema: {e}"))?;
            lits.push(lit);
        }
        let id = nodes.len() as u32;
        nodes.push(SchemaNode::Enum(lits));
        return Ok(id);
    }

    // `anyOf` / `oneOf`
    for union_key in ["anyOf", "oneOf"] {
        if let Some(arr) = obj.get(union_key).and_then(|v| v.as_array()) {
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
            let id = nodes.len() as u32;
            nodes.push(SchemaNode::Object {
                props,
                required_mask,
                additional,
            });
            Ok(id)
        }
        _ => Ok(0),
    }
}

/// Parse OpenAI Chat Completions `response_format` or OpenAI Responses `text.format`.
pub fn parse_response_format(root: &Map<String, Value>) -> Result<Option<Arc<CompiledSchema>>, String> {
    let fmt_val = root.get("response_format").or_else(|| {
        root.get("text")
            .and_then(|t| t.as_object())
            .and_then(|tm| tm.get("format"))
    });
    let Some(val) = fmt_val else {
        return Ok(None);
    };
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
    /// Matching an exact byte literal (`lit_kind`: 0=true, 1=false, 2=null, 3=enum item).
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
    /// `cand_mask` has bit `i` set iff `props[i]` is unvisited and matches all bytes seen so far.
    ObjectFixedKey {
        node_id: u32,
        seen_mask: u64,
        cand_mask: u64,
        pos: u16, // byte offset inside `quoted_key_bytes` (starts at 1 after `"`)
    },
    /// Matching an open property key (`additionalProperties != false`, opening `"` already consumed).
    ObjectFreeKey {
        node_id: u32,
        seen_mask: u64,
        escaped: bool,
        unicode_rem: u8,
        /// Captured raw key bytes (including leading `"`, up to 128B) to match known `properties`.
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
        SchemaNode::Enum(v) => v[lit_idx as usize].as_slice(),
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
            let (props, req_mask, additional) = match &schema.nodes[*node_id as usize] {
                SchemaNode::Object {
                    props,
                    required_mask,
                    additional,
                } => (props.as_slice(), *required_mask, additional),
                SchemaNode::Any => (&[][..], 0u64, &AdditionalProps::True),
                _ => return,
            };
            if b == b'}' {
                if !*after_comma && (*seen_mask & req_mask) == req_mask {
                    let mut next = br.clone();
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
                        let mut cand_mask: u64 = 0;
                        for (idx, (_, _, q)) in props.iter().enumerate() {
                            if idx < 64 && (*seen_mask & (1u64 << idx)) == 0 && q.len() >= 2 && q[0] == b'"' {
                                cand_mask |= 1u64 << idx;
                            }
                        }
                        if cand_mask != 0 {
                            let mut next = br.clone();
                            *next.stack.last_mut().unwrap() = Frame::ObjectFixedKey {
                                node_id: *node_id,
                                seen_mask: *seen_mask,
                                cand_mask,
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
            cand_mask,
            pos,
        } => {
            let SchemaNode::Object { props, .. } = &schema.nodes[*node_id as usize] else {
                return;
            };
            let p = *pos as usize;
            let mut next_cands: u64 = 0;
            let mut exact_match: Option<usize> = None;
            for (idx, (_, _, q)) in props.iter().enumerate() {
                if idx >= 64 || (*cand_mask & (1u64 << idx)) == 0 {
                    continue;
                }
                if p < q.len() && q[p] == b {
                    if p + 1 == q.len() {
                        exact_match = Some(idx);
                    } else {
                        next_cands |= 1u64 << idx;
                    }
                }
            }
            if next_cands != 0 {
                let mut next = br.clone();
                *next.stack.last_mut().unwrap() = Frame::ObjectFixedKey {
                    node_id: *node_id,
                    seen_mask: *seen_mask,
                    cand_mask: next_cands,
                    pos: pos + 1,
                };
                push_unique(out, next);
            }
            if let Some(idx) = exact_match {
                let mut next = br.clone();
                let new_seen = *seen_mask | (1u64 << idx);
                let val_node = props[idx].1;
                *next.stack.last_mut().unwrap() = Frame::ObjectColon {
                    node_id: *node_id,
                    seen_mask: new_seen,
                    val_node,
                };
                push_unique(out, next);
            }
        }
        Frame::ObjectFreeKey {
            node_id,
            seen_mask,
            escaped,
            unicode_rem,
            buf,
        } => {
            let mut next = br.clone();
            let mut new_buf = buf.clone();
            if new_buf.len() < 128 {
                new_buf.push(b);
            }
            if *unicode_rem > 0 {
                if !is_hex(b) {
                    return;
                }
                *next.stack.last_mut().unwrap() = Frame::ObjectFreeKey {
                    node_id: *node_id,
                    seen_mask: *seen_mask,
                    escaped: false,
                    unicode_rem: unicode_rem - 1,
                    buf: new_buf,
                };
                push_unique(out, next);
            } else if *escaped {
                match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        *next.stack.last_mut().unwrap() = Frame::ObjectFreeKey {
                            node_id: *node_id,
                            seen_mask: *seen_mask,
                            escaped: false,
                            unicode_rem: 0,
                            buf: new_buf,
                        };
                        push_unique(out, next);
                    }
                    b'u' => {
                        *next.stack.last_mut().unwrap() = Frame::ObjectFreeKey {
                            node_id: *node_id,
                            seen_mask: *seen_mask,
                            escaped: false,
                            unicode_rem: 4,
                            buf: new_buf,
                        };
                        push_unique(out, next);
                    }
                    _ => {}
                }
            } else if b == b'"' {
                let (mut new_seen, mut val_node) = (*seen_mask, 0u32);
                if let SchemaNode::Object {
                    props, additional, ..
                } = &schema.nodes[*node_id as usize]
                {
                    let mut matched = false;
                    for (idx, (_, vn, q)) in props.iter().enumerate() {
                        if *q == new_buf {
                            if idx < 64 {
                                new_seen |= 1u64 << idx;
                            }
                            val_node = *vn;
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        if let AdditionalProps::Schema(sn) = additional {
                            val_node = *sn;
                        }
                    }
                }
                *next.stack.last_mut().unwrap() = Frame::ObjectColon {
                    node_id: *node_id,
                    seen_mask: new_seen,
                    val_node,
                };
                push_unique(out, next);
            } else if b == b'\\' {
                *next.stack.last_mut().unwrap() = Frame::ObjectFreeKey {
                    node_id: *node_id,
                    seen_mask: *seen_mask,
                    escaped: true,
                    unicode_rem: 0,
                    buf: new_buf,
                };
                push_unique(out, next);
            } else if b >= 0x20 {
                *next.stack.last_mut().unwrap() = Frame::ObjectFreeKey {
                    node_id: *node_id,
                    seen_mask: *seen_mask,
                    escaped: false,
                    unicode_rem: 0,
                    buf: new_buf,
                };
                push_unique(out, next);
            }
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
        SchemaNode::Object { .. } => {
            if b == b'{' {
                let mut next = br.clone();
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
        SchemaNode::Enum(lits) => {
            for (idx, lit) in lits.iter().enumerate() {
                if !lit.is_empty() && lit[0] == b {
                    let mut next = br.clone();
                    if lit.len() == 1 {
                        complete_value(&mut next.stack);
                    } else {
                        *next.stack.last_mut().unwrap() = Frame::Literal {
                            node_id,
                            lit_idx: idx as u16,
                            pos: 1,
                        };
                    }
                    push_unique(out, next);
                }
            }
        }
        SchemaNode::AnyOf(subs) => {
            // One level deep: `flatten_unions` left no `AnyOf` among them.
            for &sub_id in subs {
                step_value_start(schema, br, sub_id, b, out);
            }
        }
    }
}

/// Active JSON Schema FSM runner (holds current NFA branch set).
#[derive(Clone, Debug)]
pub struct JsonFsm {
    schema: Arc<CompiledSchema>,
    branches: Vec<Branch>,
}

impl JsonFsm {
    pub fn new(schema: Arc<CompiledSchema>) -> Self {
        let init = Branch {
            stack: vec![Frame::Value(schema.root)],
        };
        Self {
            schema,
            branches: vec![init],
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
        if next.is_empty() {
            return false;
        }
        self.branches = next;
        true
    }

    /// Advance by a slice of bytes; returns false if invalid (atomic: state unchanged on false).
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        let mut cur = self.branches.clone();
        let mut nxt = Vec::new();
        for &b in bytes {
            nxt.clear();
            for br in &cur {
                step_branch(&self.schema, br, b, &mut nxt);
            }
            if nxt.is_empty() {
                return false;
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        self.branches = cur;
        true
    }

    /// Side-effect-free probe checking whether `bytes` is a valid continuation from the current state.
    pub fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut cur = self.branches.clone();
        let mut nxt = Vec::new();
        for &b in bytes {
            nxt.clear();
            for br in &cur {
                step_branch(&self.schema, br, b, &mut nxt);
            }
            if nxt.is_empty() {
                return false;
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        true
    }

    /// Stable 64-bit FNV-1a hash of `(schema.fingerprint, branches)` for the 256-slot bitmask LRU.
    pub fn state_hash(&self) -> u64 {
        let mut h = 14695981039346656037u64;
        fnv1a_u64(&mut h, self.schema.fingerprint);
        fnv1a_u64(&mut h, self.branches.len() as u64);
        for br in &self.branches {
            fnv1a_u64(&mut h, br.stack.len() as u64);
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
                        cand_mask,
                        pos,
                    } => {
                        fnv1a_u64(&mut h, 6);
                        fnv1a_u64(&mut h, ((*node_id as u64) << 16) | (*pos as u64));
                        fnv1a_u64(&mut h, *seen_mask);
                        fnv1a_u64(&mut h, *cand_mask);
                    }
                    Frame::ObjectFreeKey {
                        node_id,
                        seen_mask,
                        escaped,
                        unicode_rem,
                        buf,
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

        let words = (vocab_size + 63) / 64;
        let mut bits = vec![0u64; words];
        let eos_id = tok.eos_token_id();
        let accept = fsm.is_accepting();
        let mut any_allowed = false;

        if accept && eos_id >= 0 && (eos_id as usize) < vocab_size {
            bits[(eos_id as usize) >> 6] |= 1u64 << ((eos_id as usize) & 63);
            any_allowed = true;
        }

        for id in 0..vocab_size {
            let Some((bytes, is_special)) = tok.token_bytes(id as i32) else {
                continue;
            };
            if is_special || bytes.is_empty() {
                continue;
            }
            if fsm.can_advance_bytes(bytes) {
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
    in_thinking: bool,
    think_end_id: Option<i32>,
    think_tail: String,
    consumed_tokens: usize,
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
            in_thinking: starts_in_thinking,
            think_end_id,
            think_tail: String::new(),
            consumed_tokens: 0,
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
        if generated.len() < self.consumed_tokens {
            // Rollback / reset safety
            self.fsm = JsonFsm::new(Arc::clone(self.fsm.schema()));
            self.reply = self.new_reply();
            self.consumed_tokens = 0;
            self.think_tail.clear();
        }
        while self.consumed_tokens < generated.len() {
            let tid = generated[self.consumed_tokens];
            self.consumed_tokens += 1;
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
