//! Request parameter parsing, validation, effort/thinking resolution, default token
//! budget scaling, prefix-cache salt/breakpoint computation, and message/tool parsing.

use crate::template::{
    encode_messages_1214_with_opts, last_user_index, strip_billing_headers, ChatMessage, ChatRole,
    ContentBlock, RenderOpts, ToolCallSpec, ToolChoiceMode, ToolDef, USER_TOKEN,
};
use crate::tokenizer::ModelTokenizer;
use crate::vision::RawImageSource;
use rand::Rng as _;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::sync::OnceLock;

pub const MAX_JSON_DEPTH: usize = 64;

#[derive(Clone, Debug)]
pub struct ApiParamError {
    pub param: &'static str,
    pub code: &'static str,
    pub message: String,
}

impl ApiParamError {
    pub fn invalid_param(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            param,
            code: "invalid_parameter",
            message: message.into(),
        }
    }

    pub fn invalid_request(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            param,
            code: "invalid_request_error",
            message: message.into(),
        }
    }

    pub fn context_exceeded(message: impl Into<String>) -> Self {
        Self {
            param: "max_tokens",
            code: "context_length_exceeded",
            message: message.into(),
        }
    }

    pub fn to_openai_json(&self) -> String {
        serde_json::json!({
            "error": {
                "type": "invalid_request_error",
                "param": self.param,
                "code": self.code,
                "message": self.message,
            }
        })
        .to_string()
    }

    pub fn to_anthropic_json(&self) -> String {
        serde_json::json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": self.message,
            }
        })
        .to_string()
    }
}

/// Strict RFC 8259 JSON parser with max nesting depth 64.
pub fn parse_json_strict(bytes: &[u8]) -> Result<Value, String> {
    let val: Value = serde_json::from_slice(bytes).map_err(|e| format!("invalid JSON: {e}"))?;
    check_json_depth(&val, 0)?;
    Ok(val)
}

fn check_json_depth(v: &Value, depth: usize) -> Result<(), String> {
    if depth > MAX_JSON_DEPTH {
        return Err(format!("JSON nesting depth exceeds maximum {MAX_JSON_DEPTH}"));
    }
    match v {
        Value::Array(arr) => {
            for item in arr {
                check_json_depth(item, depth + 1)?;
            }
        }
        Value::Object(map) => {
            for item in map.values() {
                check_json_depth(item, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// FNV-1a 64-bit followed by splitmix64, mapping 0 -> 1 so non-null salts never collide with 0.
pub fn hash_cache_salt(salt: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in salt.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = h;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if z == 0 { 1 } else { z }
}

/// Parse an effort JSON value (`none/off/minimal/low/medium/high/xhigh/max/ultra` or int 0..=100).
pub fn parse_effort_value(v: &Value) -> Result<i32, String> {
    match v {
        Value::String(s) => {
            let trimmed = s.trim();
            match trimmed.to_ascii_lowercase().as_str() {
                "none" | "off" => Ok(0),
                "minimal" | "low" => Ok(50),
                "medium" | "high" | "xhigh" => Ok(75),
                "max" | "ultra" => Ok(100),
                other => {
                    if let Ok(n) = other.parse::<i32>() {
                        if (0..=100).contains(&n) {
                            return Ok(n);
                        }
                    }
                    Err(format!(
                        "invalid reasoning_effort '{s}' (expected off/none/minimal/low/medium/high/xhigh/max/ultra or integer 0..=100)"
                    ))
                }
            }
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if (0..=100).contains(&i) {
                    return Ok(i as i32);
                }
            }
            Err(format!("invalid numeric reasoning_effort '{n}' (expected integer 0..=100)"))
        }
        _ => Err("reasoning_effort must be a string or integer in 0..=100".to_string()),
    }
}

fn thinking_field_disables(v: &Value) -> bool {
    match v {
        Value::Bool(false) => true,
        Value::String(s) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "disabled" | "off" | "none" | "false"
        ),
        Value::Object(m) => m
            .get("type")
            .and_then(|t| t.as_str())
            .map(|t| {
                matches!(
                    t.trim().to_ascii_lowercase().as_str(),
                    "disabled" | "off" | "none"
                )
            })
            .unwrap_or(false),
        _ => false,
    }
}

/// Global thinking kill-switch across OpenAI and Anthropic payloads.
pub fn thinking_allowed(root: &Map<String, Value>) -> bool {
    if root.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
        return false;
    }
    if let Some(t) = root.get("thinking") {
        if thinking_field_disables(t) {
            return false;
        }
    }
    if let Some(ctk) = root.get("chat_template_kwargs").and_then(|v| v.as_object()) {
        if ctk.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
            return false;
        }
        if let Some(t) = ctk.get("thinking") {
            if thinking_field_disables(t) {
                return false;
            }
        }
    }
    true
}

/// Resolve OpenAI / Responses `(thinking_enabled, reasoning_effort)`.
pub fn resolve_openai_thinking(root: &Map<String, Value>) -> Result<(bool, i32), ApiParamError> {
    let candidate = root
        .get("reasoning_effort")
        .filter(|v| !v.is_null())
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|v| v.as_object())
                .and_then(|m| m.get("reasoning_effort"))
                .filter(|v| !v.is_null())
        })
        .or_else(|| {
            root.get("reasoning")
                .and_then(|v| v.as_object())
                .and_then(|m| m.get("effort"))
                .filter(|v| !v.is_null())
        })
        .or_else(|| {
            root.get("output_config")
                .and_then(|v| v.as_object())
                .and_then(|m| m.get("effort"))
                .filter(|v| !v.is_null())
        });

    let mut effort = match candidate {
        Some(v) => parse_effort_value(v).map_err(|m| ApiParamError::invalid_param("reasoning_effort", m))?,
        None => 75,
    };

    if !thinking_allowed(root) {
        effort = 0;
    }
    Ok((effort > 0, effort))
}

/// Resolve Anthropic `(thinking_enabled, reasoning_effort)`.
/// Omitting `thinking` defaults to OFF (unlike OpenAI which defaults to ON at effort 75).
pub fn resolve_anthropic_thinking(root: &Map<String, Value>) -> (bool, i32) {
    if !thinking_allowed(root) {
        return (false, 0);
    }
    let thinking_obj = root.get("thinking").and_then(|v| v.as_object());
    let enabled = thinking_obj
        .and_then(|m| m.get("type"))
        .and_then(|v| v.as_str())
        .map(|t| {
            let l = t.trim().to_ascii_lowercase();
            l == "enabled" || l == "adaptive"
        })
        .unwrap_or(false);
    if !enabled {
        return (false, 0);
    }

    // 1. Check output_config.effort first
    if let Some(eff_val) = root
        .get("output_config")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("effort"))
        .filter(|v| !v.is_null())
    {
        if let Some(i) = eff_val.as_i64() {
            if i <= 0 {
                return (false, 0);
            }
            return (true, i.min(100) as i32);
        }
        if let Ok(parsed) = parse_effort_value(eff_val) {
            if parsed <= 0 {
                return (false, 0);
            }
            return (true, parsed);
        }
    }

    // 2. Fall back to thinking.budget_tokens tiers
    if let Some(bt_val) = thinking_obj.and_then(|m| m.get("budget_tokens")) {
        if let Some(bt) = bt_val.as_f64() {
            if bt.is_finite() && bt > 0.0 {
                let eff = if bt <= 2048.0 {
                    25
                } else if bt <= 8192.0 {
                    50
                } else if bt <= 24576.0 {
                    75
                } else {
                    100
                };
                return (true, eff);
            }
        }
    }

    (true, 75)
}

/// Default OpenAI / Responses output token limit scaled by effective reasoning effort.
pub fn default_openai_max_tokens(reasoning_effort: i32) -> i32 {
    if reasoning_effort <= 0 {
        8_192
    } else if reasoning_effort >= 100 {
        262_144
    } else {
        65_536
    }
}

#[derive(Clone, Debug)]
pub struct ParsedSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

fn parse_finite_f32(
    root: &Map<String, Value>,
    key: &'static str,
    default: f32,
) -> Result<(f32, Option<f64>), ApiParamError> {
    let Some(v) = root.get(key) else {
        return Ok((default, None));
    };
    if v.is_null() {
        return Ok((default, None));
    }
    let Some(f) = v.as_f64() else {
        return Err(ApiParamError::invalid_param(
            key,
            format!("{key} must be a finite number"),
        ));
    };
    if !f.is_finite() {
        return Err(ApiParamError::invalid_param(
            key,
            format!("{key} must be finite"),
        ));
    }
    let f32v = f as f32;
    if !f32v.is_finite() {
        return Err(ApiParamError::invalid_param(
            key,
            format!("{key} overflows f32"),
        ));
    }
    Ok((f32v, Some(f)))
}

/// PR #35 (credit @Blackwellboy): DS41_DEFAULT_TOP_P / DS41_DEFAULT_TOP_K defaults when requests omit them.
pub fn parse_default_sampling(top_p: Option<&str>, top_k: Option<&str>) -> (f64, i32) {
    let p = top_p
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|p| (*p as f32) > 0.0 && *p <= 1.0 && p.is_finite());
    let k = top_k
        .and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|k| *k >= 0);
    (p.unwrap_or(1.0), k.unwrap_or(0))
}

pub fn default_sampling() -> (f64, i32) {
    static V: OnceLock<(f64, i32)> = OnceLock::new();
    *V.get_or_init(|| {
        parse_default_sampling(
            std::env::var("DS41_DEFAULT_TOP_P").ok().as_deref(),
            std::env::var("DS41_DEFAULT_TOP_K").ok().as_deref(),
        )
    })
}

/// PR #40 (credit @Blackwellboy): `drop_thinking` (request or `chat_template_kwargs`), default from `DS41_DROP_THINKING`.
pub fn parse_render_opts_with(root: &Map<String, Value>, drop_default: bool) -> RenderOpts {
    let kwargs = root.get("chat_template_kwargs").and_then(|v| v.as_object());
    let drop_thinking = root
        .get("drop_thinking")
        .or_else(|| kwargs.and_then(|k| k.get("drop_thinking")))
        .and_then(|v| v.as_bool())
        .unwrap_or(drop_default);
    RenderOpts {
        drop_thinking,
        last_user: None,
    }
}

pub fn parse_render_opts(root: &Map<String, Value>) -> RenderOpts {
    static DROP: OnceLock<bool> = OnceLock::new();
    let dflt = *DROP.get_or_init(|| {
        std::env::var("DS41_DROP_THINKING")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
    });
    parse_render_opts_with(root, dflt)
}

/// PR #53 (credit @Blackwellboy): optional repeat-prompt cache breakpoint before the end of long `/v1/completions` prompts.
pub fn completion_tail_cfg() -> (usize, usize) {
    let num = |key: &str, dflt: usize| {
        std::env::var(key)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(dflt)
    };
    // Off by default: the cut splits the last long prefill chunk, and up to 2,047 tokens then run without the 4x row split.
    // DS41_COMPLETION_TAIL=64 suits servers that get the same long prompt again and again.
    (num("DS41_COMPLETION_TAIL", 0), num("DS41_COMPLETION_TAIL_MIN", 1024))
}

pub fn completion_breakpoint_for(
    tail: usize,
    min_len: usize,
    bypass_cache: bool,
    explicit_bp: u32,
    prompt_len: usize,
) -> u32 {
    if bypass_cache || explicit_bp != 0 || tail == 0 {
        return explicit_bp;
    }
    if prompt_len <= tail || prompt_len < min_len || prompt_len > u32::MAX as usize {
        return 0;
    }
    let cut = prompt_len - tail;
    if cut >= 16 { (cut & !15) as u32 } else { cut as u32 }
}

pub fn parse_sampling(root: &Map<String, Value>) -> Result<ParsedSampling, ApiParamError> {
    let (def_top_p, def_top_k) = default_sampling();
    let (temperature, temp_raw) = parse_finite_f32(root, "temperature", 1.0)?;
    if temperature < 0.0 {
        return Err(ApiParamError::invalid_param(
            "temperature",
            "temperature must be >= 0.0",
        ));
    }
    if let Some(raw) = temp_raw {
        if raw > 0.0 && temperature == 0.0 {
            return Err(ApiParamError::invalid_param(
                "temperature",
                "temperature is positive but underflows f32 to 0.0",
            ));
        }
    }

    let (top_p, top_p_raw) = parse_finite_f32(root, "top_p", def_top_p as f32)?;
    if top_p <= 0.0 || top_p > 1.0 || top_p_raw.map_or(false, |r| r <= 0.0 || r > 1.0) {
        return Err(ApiParamError::invalid_param(
            "top_p",
            "top_p must be in (0.0, 1.0]",
        ));
    }

    let top_k = match root.get("top_k") {
        None | Some(Value::Null) => def_top_k,
        Some(Value::Number(n)) => {
            let Some(i) = n.as_i64() else {
                return Err(ApiParamError::invalid_param(
                    "top_k",
                    "top_k must be an integer in [-1, i32::MAX]",
                ));
            };
            if i < -1 || i > i32::MAX as i64 {
                return Err(ApiParamError::invalid_param(
                    "top_k",
                    "top_k must be in [-1, i32::MAX]",
                ));
            }
            if i == -1 { 0 } else { i as i32 }
        }
        _ => {
            return Err(ApiParamError::invalid_param(
                "top_k",
                "top_k must be an integer",
            ))
        }
    };

    let (min_p, _) = parse_finite_f32(root, "min_p", 0.0)?;
    if !(0.0..=1.0).contains(&min_p) {
        return Err(ApiParamError::invalid_param(
            "min_p",
            "min_p must be in [0.0, 1.0]",
        ));
    }

    let (repetition_penalty, _) = parse_finite_f32(root, "repetition_penalty", 1.0)?;
    if repetition_penalty <= 0.0 || repetition_penalty > 100.0 {
        return Err(ApiParamError::invalid_param(
            "repetition_penalty",
            "repetition_penalty must be in (0.0, 100.0]",
        ));
    }

    let (presence_penalty, _) = parse_finite_f32(root, "presence_penalty", 0.0)?;
    if !(-2.0..=2.0).contains(&presence_penalty) {
        return Err(ApiParamError::invalid_param(
            "presence_penalty",
            "presence_penalty must be in [-2.0, 2.0]",
        ));
    }

    let (frequency_penalty, _) = parse_finite_f32(root, "frequency_penalty", 0.0)?;
    if !(-2.0..=2.0).contains(&frequency_penalty) {
        return Err(ApiParamError::invalid_param(
            "frequency_penalty",
            "frequency_penalty must be in [-2.0, 2.0]",
        ));
    }

    let seed = match root.get("seed") {
        None | Some(Value::Null) => rand::rng().random::<u64>(),
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                u
            } else if let Some(i) = n.as_i64() {
                i as u64
            } else {
                return Err(ApiParamError::invalid_param(
                    "seed",
                    "seed must be a 64-bit integer",
                ));
            }
        }
        _ => {
            return Err(ApiParamError::invalid_param(
                "seed",
                "seed must be an integer",
            ))
        }
    };

    Ok(ParsedSampling {
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
        seed,
    })
}

/// Parse optional positive integer max_tokens from priority-ordered keys (e.g.,
/// `["max_tokens", "max_completion_tokens", "max_output_tokens"]`).
pub fn parse_explicit_max_tokens(
    root: &Map<String, Value>,
    keys: &[&'static str],
) -> Result<Option<i32>, ApiParamError> {
    for &key in keys {
        if let Some(v) = root.get(key) {
            if v.is_null() {
                continue;
            }
            let Some(n) = v.as_i64() else {
                return Err(ApiParamError::invalid_param(
                    key,
                    format!("{key} must be an integer >= 1"),
                ));
            };
            if n < 1 {
                return Err(ApiParamError::invalid_param(
                    key,
                    format!("{key} must be >= 1"),
                ));
            }
            return Ok(Some(n.min(i32::MAX as i64) as i32));
        }
    }
    Ok(None)
}

pub fn clamp_max_tokens_to_context(
    requested: i32,
    prompt_len: usize,
    max_model_len: usize,
) -> Result<i32, ApiParamError> {
    let remaining = max_model_len.saturating_sub(prompt_len);
    if remaining == 0 {
        return Err(ApiParamError::context_exceeded(format!(
            "prompt length ({prompt_len}) exceeds or equals max_model_len ({max_model_len})"
        )));
    }
    Ok((requested.max(1) as usize).min(remaining).min(i32::MAX as usize) as i32)
}

pub fn parse_bool_field(
    root: &Map<String, Value>,
    key: &'static str,
    default: bool,
) -> Result<bool, ApiParamError> {
    match root.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err(ApiParamError::invalid_param(
            key,
            format!("{key} must be a boolean"),
        )),
    }
}

#[derive(Clone, Debug, Default)]
pub struct ParsedCacheControls {
    pub cache_salt_hash: u64,
    pub ignore_eos: bool,
    pub bypass_cache: bool,
    pub cache_breakpoint: u32,
}

pub fn parse_cache_controls(root: &Map<String, Value>) -> Result<ParsedCacheControls, ApiParamError> {
    let ignore_eos = parse_bool_field(root, "ignore_eos", false)?;
    let cache_prompt = parse_bool_field(root, "cache_prompt", true)?;
    let bypass_cache = !cache_prompt;
    let cache_breakpoint = match root.get("cache_breakpoint") {
        None | Some(Value::Null) => 0,
        Some(Value::Number(n)) => {
            let Some(u) = n.as_u64().filter(|&v| v <= u32::MAX as u64) else {
                return Err(ApiParamError::invalid_param(
                    "cache_breakpoint",
                    "cache_breakpoint must be a non-negative 32-bit integer",
                ));
            };
            u as u32
        }
        _ => {
            return Err(ApiParamError::invalid_param(
                "cache_breakpoint",
                "cache_breakpoint must be an integer",
            ))
        }
    };

    let salt_val = root
        .get("cache_salt")
        .filter(|v| !v.is_null())
        .map(|v| ("cache_salt", v))
        .or_else(|| {
            root.get("prompt_cache_key")
                .filter(|v| !v.is_null())
                .map(|v| ("prompt_cache_key", v))
        });

    let cache_salt_hash = match salt_val {
        None => 0,
        Some((_k, Value::String(s))) => {
            if s.is_empty() {
                0
            } else {
                hash_cache_salt(s)
            }
        }
        Some((k, _)) => {
            return Err(ApiParamError::invalid_param(
                k,
                format!("{k} must be a string"),
            ))
        }
    };

    Ok(ParsedCacheControls {
        cache_salt_hash,
        ignore_eos,
        bypass_cache,
        cache_breakpoint,
    })
}

pub fn parse_openai_stops(root: &Map<String, Value>) -> Result<Vec<String>, ApiParamError> {
    let Some(v) = root.get("stop") else {
        return Ok(Vec::new());
    };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => Ok(if s.is_empty() {
            Vec::new()
        } else {
            vec![s.clone()]
        }),
        Value::Array(arr) => {
            if arr.len() > 16 {
                return Err(ApiParamError::invalid_request(
                    "stop",
                    "stop array may contain at most 16 sequences",
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(ApiParamError::invalid_request(
                        "stop",
                        "all entries in stop must be strings",
                    ));
                };
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        _ => Err(ApiParamError::invalid_request(
            "stop",
            "stop must be a string or array of up to 16 strings",
        )),
    }
}

pub fn parse_anthropic_stops(root: &Map<String, Value>) -> Result<Vec<String>, ApiParamError> {
    let Some(v) = root.get("stop_sequences") else {
        return Ok(Vec::new());
    };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(arr) => {
            if arr.len() > 64 {
                return Err(ApiParamError::invalid_request(
                    "stop_sequences",
                    "stop_sequences may contain at most 64 sequences",
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(ApiParamError::invalid_request(
                        "stop_sequences",
                        "all entries in stop_sequences must be strings",
                    ));
                };
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        _ => Err(ApiParamError::invalid_request(
            "stop_sequences",
            "stop_sequences must be an array of strings",
        )),
    }
}

/// Parse OpenAI, flat, or Anthropic `tools` array into normalized `ToolDef`s.
pub fn parse_tools(root: &Map<String, Value>) -> Result<Vec<ToolDef>, String> {
    let Some(v) = root.get("tools") else {
        return Ok(Vec::new());
    };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = v.as_array() else {
        return Err("tools must be an array".to_string());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            return Err("each tool entry must be an object".to_string());
        };
        let fn_obj = if let Some(f) = obj.get("function").and_then(|x| x.as_object()) {
            f
        } else {
            obj
        };
        let Some(name) = fn_obj.get("name").and_then(|x| x.as_str()) else {
            return Err("tool definition missing function.name / name".to_string());
        };
        let mut schema = Map::new();
        schema.insert("name".to_string(), Value::String(name.to_string()));
        if let Some(desc) = fn_obj.get("description") {
            schema.insert("description".to_string(), desc.clone());
        }
        if let Some(params) = fn_obj.get("parameters") {
            schema.insert("parameters".to_string(), params.clone());
        } else if let Some(input_schema) = fn_obj.get("input_schema") {
            schema.insert("parameters".to_string(), input_schema.clone());
        }
        out.push(ToolDef {
            name: name.to_string(),
            schema_obj: Value::Object(schema),
        });
    }
    Ok(out)
}

pub fn parse_tool_choice(root: &Map<String, Value>) -> Result<ToolChoiceMode, String> {
    let Some(v) = root.get("tool_choice") else {
        return Ok(ToolChoiceMode::Auto);
    };
    match v {
        Value::Null => Ok(ToolChoiceMode::Auto),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(ToolChoiceMode::Auto),
            "none" => Ok(ToolChoiceMode::None),
            "required" | "any" => Ok(ToolChoiceMode::Required),
            other => Err(format!("unsupported tool_choice '{other}'")),
        },
        Value::Object(m) => {
            let t = m
                .get("type")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            match t.as_str() {
                "auto" => Ok(ToolChoiceMode::Auto),
                "none" => Ok(ToolChoiceMode::None),
                "required" | "any" => Ok(ToolChoiceMode::Required),
                "function" => {
                    let name = m
                        .get("function")
                        .and_then(|f| f.as_object())
                        .and_then(|f| f.get("name"))
                        .and_then(|x| x.as_str())
                        .or_else(|| m.get("name").and_then(|x| x.as_str()))
                        .ok_or_else(|| "tool_choice function missing name".to_string())?;
                    Ok(ToolChoiceMode::Specific(name.to_string()))
                }
                "tool" => {
                    let name = m
                        .get("name")
                        .and_then(|x| x.as_str())
                        .ok_or_else(|| "tool_choice tool missing name".to_string())?;
                    Ok(ToolChoiceMode::Specific(name.to_string()))
                }
                _ => Err(format!("unsupported tool_choice object type '{t}'")),
            }
        }
        _ => Err("tool_choice must be a string or object".to_string()),
    }
}

fn extract_image_source(
    block: &Map<String, Value>,
    vision_enabled: bool,
    allow_images: bool,
) -> Result<RawImageSource, String> {
    if !vision_enabled {
        return Err("vision is disabled; start server with --vision".to_string());
    }
    if !allow_images {
        return Err("image content blocks are only allowed in user or tool_result messages".to_string());
    }
    let btype = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if btype == "image_url" || btype == "input_image" {
        let iu = block
            .get("image_url")
            .ok_or_else(|| format!("{btype} block missing image_url"))?;
        let url = match iu {
            Value::String(s) => s.clone(),
            Value::Object(m) => m
                .get("url")
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("{btype}.image_url missing url"))?
                .to_string(),
            _ => return Err(format!("{btype}.image_url must be string or object")),
        };
        return Ok(RawImageSource::DataUrl(url));
    }
    if btype == "image" {
        if let Some(src) = block.get("source").and_then(|x| x.as_object()) {
            let stype = src.get("type").and_then(|x| x.as_str()).unwrap_or("");
            if stype == "base64" {
                let media_type = src
                    .get("media_type")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| "image.source missing media_type".to_string())?
                    .to_string();
                let data = src
                    .get("data")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| "image.source missing data".to_string())?
                    .to_string();
                return Ok(RawImageSource::Base64 { media_type, data });
            }
            if stype == "url" || src.contains_key("url") {
                let url = src
                    .get("url")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| "image.source missing url".to_string())?
                    .to_string();
                return Ok(RawImageSource::DataUrl(url));
            }
            return Err(format!("unsupported image.source.type '{stype}'"));
        }
        if let Some(url) = block.get("url").and_then(|x| x.as_str()) {
            return Ok(RawImageSource::DataUrl(url.to_string()));
        }
        return Err("image block missing source or url".to_string());
    }
    Err(format!("unsupported image block type '{btype}'"))
}

fn parse_content_blocks(
    val: &Value,
    strip_billing: bool,
    vision_enabled: bool,
    allow_images: bool,
    collect_thinking: Option<&mut Vec<String>>,
    collect_tool_uses: Option<&mut Vec<ToolCallSpec>>,
    images: &mut Vec<RawImageSource>,
) -> Result<Vec<ContentBlock>, String> {
    let mut blocks = Vec::new();
    match val {
        Value::Null => {}
        Value::String(s) => {
            if strip_billing {
                if let Some(clean) = strip_billing_headers(s) {
                    if !clean.is_empty() {
                        blocks.push(ContentBlock::Text(clean));
                    }
                }
            } else if !s.is_empty() {
                blocks.push(ContentBlock::Text(s.clone()));
            }
        }
        Value::Array(arr) => {
            let mut think_opt = collect_thinking;
            let mut tu_opt = collect_tool_uses;
            for item in arr {
                let Some(obj) = item.as_object() else {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() {
                            blocks.push(ContentBlock::Text(s.to_string()));
                        }
                    }
                    continue;
                };
                let btype = obj.get("type").and_then(|x| x.as_str()).unwrap_or("");
                match btype {
                    "text" | "input_text" | "output_text" => {
                        let t = obj.get("text").and_then(|x| x.as_str()).unwrap_or("");
                        if strip_billing {
                            if let Some(clean) = strip_billing_headers(t) {
                                if !clean.is_empty() {
                                    blocks.push(ContentBlock::Text(clean));
                                }
                            }
                        } else if !t.is_empty() {
                            blocks.push(ContentBlock::Text(t.to_string()));
                        }
                    }
                    "refusal" => {
                        if let Some(text) = obj.get("refusal").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                            blocks.push(ContentBlock::Text(text.to_string()));
                        }
                    }
                    "thinking" => {
                        if let Some(tvec) = think_opt.as_deref_mut() {
                            if let Some(t) = obj.get("thinking").and_then(|x| x.as_str()) {
                                if !t.is_empty() {
                                    tvec.push(t.to_string());
                                }
                            }
                        }
                    }
                    "redacted_thinking" => {
                        // Omitted from text blocks
                    }
                    "image" | "image_url" | "input_image" => {
                        let src = extract_image_source(obj, vision_enabled, allow_images)?;
                        images.push(src);
                        blocks.push(ContentBlock::ImagePlaceholder);
                    }
                    "tool_use" => {
                        if let Some(tcalls) = tu_opt.as_deref_mut() {
                            let name = obj
                                .get("name")
                                .and_then(|x| x.as_str())
                                .ok_or_else(|| "tool_use block missing name".to_string())?
                                .to_string();
                            let input = obj
                                .get("input")
                                .cloned()
                                .unwrap_or_else(|| Value::Object(Map::new()));
                            tcalls.push(ToolCallSpec {
                                name,
                                arguments: input,
                            });
                        }
                    }
                    "tool_result" => {
                        let inner_val = obj.get("content").unwrap_or(&Value::Null);
                        let inner_blocks = parse_content_blocks(
                            inner_val,
                            strip_billing,
                            vision_enabled,
                            allow_images,
                            None,
                            None,
                            images,
                        )?;
                        blocks.push(ContentBlock::ToolResult(inner_blocks));
                    }
                    _ => {
                        if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                            if !t.is_empty() {
                                blocks.push(ContentBlock::Text(t.to_string()));
                            }
                        }
                    }
                }
            }
        }
        _ => return Err("message content must be a string, array, or null".to_string()),
    }
    Ok(blocks)
}

/// The order that puts tool results in the order of their calls, or `None` if they already are
/// (or a result does not name one of the calls, so there is nothing to go by).
fn call_order(results: &[Option<&str>], calls: &[&str]) -> Option<Vec<usize>> {
    let pos: Vec<usize> = results
        .iter()
        .map(|r| r.and_then(|id| calls.iter().position(|c| *c == id)))
        .collect::<Option<_>>()?;
    if pos.windows(2).all(|w| w[0] <= w[1]) {
        return None;
    }
    let mut order: Vec<usize> = (0..pos.len()).collect();
    order.sort_by_key(|&i| pos[i]);
    Some(order)
}

/// Clients may send the results of parallel tool calls in any order and link each one to its call by
/// id. The prompt has no ids, so the model matches results to calls by position: put them in the
/// order of the calls. Handles chat `tool` messages, Anthropic `tool_result` blocks and Responses items.
/// `earlier` holds the ids of the calls that came just before `items`.
fn tool_results_in_call_order<'a>(items: &'a [Value], earlier: &[&'a str]) -> Cow<'a, [Value]> {
    fn str_of<'a>(v: &'a Value, key: &str) -> &'a str {
        v.get(key).and_then(|x| x.as_str()).unwrap_or("")
    }
    fn result_id(v: &Value) -> Option<&str> {
        let key = if str_of(v, "role") == "tool" { "tool_call_id" } else { "call_id" };
        v.get(key).and_then(|x| x.as_str())
    }
    let is_result = |v: &Value| str_of(v, "role") == "tool" || str_of(v, "type") == "function_call_output";

    let mut out = Cow::Borrowed(items);
    let mut calls: Vec<&str> = earlier.to_vec();
    // Calls of one turn can have reasoning items between them, so only a call that comes after
    // results or a message to the model starts a new list.
    let mut new_turn = true;
    let mut i = 0;
    while i < items.len() {
        let item = &items[i];
        if is_result(item) {
            // Reasoning items can separate the results too. They keep their place.
            let end = i + items[i..]
                .iter()
                .take_while(|v| is_result(v) || str_of(v, "type") == "reasoning")
                .count();
            let at: Vec<usize> = (i..end).filter(|&k| is_result(&items[k])).collect();
            let ids: Vec<Option<&str>> = at.iter().map(|&k| result_id(&items[k])).collect();
            if let Some(order) = call_order(&ids, &calls) {
                for (k, from) in order.into_iter().enumerate() {
                    out.to_mut()[at[k]] = items[at[from]].clone();
                }
            }
            new_turn = true;
            i = end;
            continue;
        }
        if !matches!(str_of(item, "type"), "function_call" | "reasoning") && str_of(item, "role") != "assistant" {
            new_turn = true;
        }
        let content = item.get("content").and_then(|v| v.as_array());
        if str_of(item, "type") == "function_call" {
            if new_turn {
                calls.clear();
                new_turn = false;
            }
            calls.push(str_of(item, "call_id"));
        } else if str_of(item, "role") == "assistant" {
            let openai = item.get("tool_calls").and_then(|v| v.as_array()).into_iter().flatten();
            let anthropic = content.into_iter().flatten().filter(|b| str_of(b, "type") == "tool_use");
            let ids: Vec<&str> = anthropic.chain(openai).map(|c| str_of(c, "id")).collect();
            if !ids.is_empty() {
                calls = ids;
            }
        } else if content.is_some() {
            // The template joins consecutive user messages. Match results across that
            // whole turn while the tool_use_id and any image parts are still together.
            let first = i;
            if str_of(item, "role") == "user" {
                while items.get(i + 1).is_some_and(|m| str_of(m, "role") == "user") {
                    i += 1;
                }
            }
            let mut results = Vec::new();
            for m in first..=i {
                for (b, block) in items[m]["content"].as_array().into_iter().flatten().enumerate() {
                    if str_of(block, "type") == "tool_result" {
                        results.push((m, b, block.get("tool_use_id").and_then(Value::as_str)));
                    }
                }
            }
            // One unknown id leaves nothing to go by for the whole turn. Then sort each message by itself.
            let known = results.iter().all(|r| r.2.is_some_and(|id| calls.contains(&id)));
            for group in results.chunk_by(|a, b| known || a.0 == b.0) {
                let ids: Vec<Option<&str>> = group.iter().map(|r| r.2).collect();
                if let Some(order) = call_order(&ids, &calls) {
                    for (k, from) in order.into_iter().enumerate() {
                        let (m, b, _) = group[k];
                        let (src, part, _) = group[from];
                        out.to_mut()[m]["content"][b] = items[src]["content"][part].clone();
                    }
                }
            }
        }
        i += 1;
    }
    out
}

pub struct ParsedChatConversation {
    pub messages: Vec<ChatMessage>,
    pub images: Vec<RawImageSource>,
    pub has_top_system: bool,
    pub openai_trailing_prefill: bool,
}

/// Parse OpenAI / Anthropic `system` + `messages` into normalized `ChatMessage` list + ordered images.
pub fn parse_chat_conversation(
    root: &Map<String, Value>,
    vision_enabled: bool,
    strip_billing: bool,
) -> Result<ParsedChatConversation, String> {
    let mut messages = Vec::new();
    let mut images = Vec::new();
    let mut has_top_system = false;

    if let Some(sys_val) = root.get("system") {
        if !sys_val.is_null() {
            let blocks = parse_content_blocks(
                sys_val,
                strip_billing,
                vision_enabled,
                false,
                None,
                None,
                &mut images,
            )?;
            if !blocks.is_empty() {
                has_top_system = true;
                messages.push(ChatMessage {
                    role: ChatRole::System,
                    blocks,
                    reasoning: None,
                    tool_calls: Vec::new(),
                });
            }
        }
    }

    let msg_arr = root
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "messages must be a non-empty array".to_string())?;
    if msg_arr.is_empty() {
        return Err("messages must be a non-empty array".to_string());
    }

    let msg_arr = tool_results_in_call_order(msg_arr, &[]);
    let mut last_msg_prefix_flag = false;

    for (idx, item) in msg_arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("messages[{idx}] must be an object"))?;
        let role_str = obj
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("messages[{idx}] missing role"))?;

        let role = match role_str {
            "system" | "developer" => ChatRole::System,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            other => return Err(format!("unsupported message role '{other}'")),
        };

        let is_last = idx + 1 == msg_arr.len();
        if is_last && role == ChatRole::Assistant {
            last_msg_prefix_flag = obj
                .get("prefix")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        }

        let allow_img = matches!(role, ChatRole::User | ChatRole::Tool);
        let do_strip = strip_billing && matches!(role, ChatRole::System | ChatRole::User);
        let mut thinking_parts = Vec::new();
        let mut tool_calls = Vec::new();

        let content_val = obj.get("content").unwrap_or(&Value::Null);
        let mut blocks = parse_content_blocks(
            content_val,
            do_strip,
            vision_enabled,
            allow_img,
            if role == ChatRole::Assistant {
                Some(&mut thinking_parts)
            } else {
                None
            },
            if role == ChatRole::Assistant {
                Some(&mut tool_calls)
            } else {
                None
            },
            &mut images,
        )?;

        let mut reasoning = None;
        if role == ChatRole::Assistant {
            // Chat may put the refusal on the message instead of in content.
            if blocks.is_empty() {
                if let Some(text) = obj.get("refusal").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    blocks.push(ContentBlock::Text(text.to_string()));
                }
            }
            // Text that starts with its own thought keeps it there, or a client that sends the thought
            // in "thinking" too would get it into the prompt twice.
            let tagged = matches!(blocks.first(), Some(ContentBlock::Text(t))
                if t.trim_start().starts_with("<think>") && t.contains("</think>"));
            if let Some(rc) = obj
                .get("reasoning_content")
                .filter(|v| !v.is_null())
                .or_else(|| obj.get("thinking").filter(|v| v.is_string() && !tagged))
                .or_else(|| obj.get("reasoning"))
                .and_then(|v| v.as_str())
            {
                if !rc.is_empty() {
                    reasoning = Some(rc.to_string());
                }
            }
            if reasoning.is_none() && !thinking_parts.is_empty() {
                reasoning = Some(thinking_parts.join("\n\n"));
            }

            if let Some(tcs) = obj.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let tc_obj = tc
                        .as_object()
                        .ok_or_else(|| "tool_calls entry must be an object".to_string())?;
                    let fn_obj = tc_obj
                        .get("function")
                        .and_then(|v| v.as_object())
                        .unwrap_or(tc_obj);
                    let name = fn_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "tool_call missing function.name".to_string())?
                        .to_string();
                    let arguments = fn_obj
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| Value::String("{}".to_string()));
                    tool_calls.push(ToolCallSpec { name, arguments });
                }
            }
        }

        messages.push(ChatMessage {
            role,
            blocks,
            reasoning,
            tool_calls,
        });
    }

    let continue_final = root
        .get("continue_final_message")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let openai_trailing_prefill = (last_msg_prefix_flag || continue_final)
        && messages.last().map(|m| &m.role) == Some(&ChatRole::Assistant);

    Ok(ParsedChatConversation {
        messages,
        images,
        has_top_system,
        openai_trailing_prefill,
    })
}

/// Parse OpenAI `/v1/responses` `instructions` + `input` into `ChatMessage` list + ordered images.
pub fn parse_responses_input(
    root: &Map<String, Value>,
    vision_enabled: bool,
) -> Result<(Vec<ChatMessage>, Vec<RawImageSource>), String> {
    parse_responses_input_after(root, vision_enabled, &[])
}

/// The same for input that continues a stored response with these tool calls (`call_id`s).
pub fn parse_responses_input_after<'a>(
    root: &'a Map<String, Value>,
    vision_enabled: bool,
    earlier_calls: &[&'a str],
) -> Result<(Vec<ChatMessage>, Vec<RawImageSource>), String> {
    let mut messages: Vec<ChatMessage> = Vec::new();
    let mut images: Vec<RawImageSource> = Vec::new();

    if let Some(inst) = root.get("instructions").and_then(|v| v.as_str()) {
        if !inst.is_empty() {
            messages.push(ChatMessage {
                role: ChatRole::System,
                blocks: vec![ContentBlock::Text(inst.to_string())],
                reasoning: None,
                tool_calls: Vec::new(),
            });
        }
    }

    let input = root
        .get("input")
        .ok_or_else(|| "responses request missing required 'input' field".to_string())?;

    match input {
        Value::String(s) => {
            messages.push(ChatMessage {
                role: ChatRole::User,
                blocks: vec![ContentBlock::Text(s.clone())],
                reasoning: None,
                tool_calls: Vec::new(),
            });
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err("responses 'input' array must not be empty".to_string());
            }
            let items = tool_results_in_call_order(items, earlier_calls);
            for (idx, item) in items.iter().enumerate() {
                let obj = item
                    .as_object()
                    .ok_or_else(|| format!("input[{idx}] must be an object"))?;
                let itype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match itype {
                    "function_call" => {
                        let name = obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| format!("input[{idx}] function_call missing name"))?
                            .to_string();
                        let args = obj
                            .get("arguments")
                            .or_else(|| obj.get("input"))
                            .cloned()
                            .unwrap_or_else(|| Value::String("{}".to_string()));
                        let tc = ToolCallSpec {
                            name,
                            arguments: args,
                        };
                        if let Some(last) = messages.last_mut() {
                            if last.role == ChatRole::Assistant {
                                last.tool_calls.push(tc);
                                continue;
                            }
                        }
                        messages.push(ChatMessage {
                            role: ChatRole::Assistant,
                            blocks: Vec::new(),
                            reasoning: None,
                            tool_calls: vec![tc],
                        });
                    }
                    "function_call_output" => {
                        let out_val = obj.get("output").unwrap_or(&Value::Null);
                        // `output` is a string or a list of input_text / input_image parts.
                        let is_parts = out_val.as_array().is_some_and(|parts| {
                            !parts.is_empty()
                                && parts.iter().all(|p| {
                                    matches!(
                                        p.get("type").and_then(|v| v.as_str()),
                                        Some("input_text" | "output_text" | "text" | "input_image")
                                    )
                                })
                        });
                        let blocks = match out_val {
                            Value::String(s) => vec![ContentBlock::Text(s.clone())],
                            Value::Null => vec![ContentBlock::Text(String::new())],
                            parts if is_parts => parse_content_blocks(
                                parts,
                                false,
                                vision_enabled,
                                true,
                                None,
                                None,
                                &mut images,
                            )?,
                            other => vec![ContentBlock::Text(
                                serde_json::to_string(other).unwrap_or_default(),
                            )],
                        };
                        messages.push(ChatMessage {
                            role: ChatRole::Tool,
                            blocks,
                            reasoning: None,
                            tool_calls: Vec::new(),
                        });
                    }
                    "reasoning" => {
                        // Explicit reasoning is part of the answer, even between parallel calls.
                        // A summary is only a fallback. Encrypted data alone adds no turn.
                        let mut text: String = match obj.get("content") {
                            Some(Value::String(t)) => t.clone(),
                            Some(Value::Array(parts)) => parts.iter()
                                .filter_map(|p| p.get("text")?.as_str())
                                .collect(),
                            _ => String::new(),
                        };
                        if text.is_empty() {
                            text.push_str(obj.get("text").and_then(Value::as_str).unwrap_or(""));
                        }
                        let explicit = !text.is_empty();
                        if !explicit {
                            text = obj.get("summary").and_then(Value::as_array).into_iter().flatten()
                                .filter_map(|p| p.get("text")?.as_str())
                                .filter(|t| !t.is_empty())
                                .collect::<Vec<_>>().join("\n");
                            if text.is_empty() {
                                continue;
                            }
                        }
                        // A thought right before another answer starts a new turn. Any other one
                        // belongs to the answer or the calls before it.
                        let starts_answer = items[idx + 1..].iter()
                            .find(|next| next.get("type").and_then(Value::as_str) != Some("reasoning"))
                            .is_some_and(|next| next.get("role").and_then(Value::as_str) == Some("assistant")
                                && !matches!(next.get("type").and_then(Value::as_str),
                                    Some("function_call" | "function_call_output")));
                        if let Some(last) = messages.last_mut().filter(|m| explicit && m.role == ChatRole::Assistant
                            && (!starts_answer || (m.blocks.is_empty() && m.tool_calls.is_empty()))) {
                            last.reasoning.get_or_insert_with(String::new).push_str(&text);
                            continue;
                        }
                        messages.push(ChatMessage {
                            role: ChatRole::Assistant,
                            blocks: Vec::new(),
                            reasoning: Some(text),
                            tool_calls: Vec::new(),
                        });
                    }
                    _ => {
                        let role_str = obj.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                        let role = match role_str {
                            "system" | "developer" => ChatRole::System,
                            "user" => ChatRole::User,
                            "assistant" => ChatRole::Assistant,
                            "tool" => ChatRole::Tool,
                            other => return Err(format!("unsupported input role '{other}'")),
                        };
                        let allow_img = matches!(role, ChatRole::User | ChatRole::Tool);
                        let content_val = obj.get("content").unwrap_or(&Value::Null);
                        let blocks = parse_content_blocks(
                            content_val,
                            false,
                            vision_enabled,
                            allow_img,
                            None,
                            None,
                            &mut images,
                        )?;
                        if role == ChatRole::Assistant {
                            if let Some(last) = messages.last_mut() {
                                if last.role == ChatRole::Assistant
                                    && last.blocks.is_empty()
                                    && last.tool_calls.is_empty()
                                    && last.reasoning.is_some()
                                {
                                    last.blocks = blocks;
                                    continue;
                                }
                            }
                        }
                        messages.push(ChatMessage {
                            role,
                            blocks,
                            reasoning: None,
                            tool_calls: Vec::new(),
                        });
                    }
                }
            }
        }
        _ => return Err("responses 'input' must be a string or array".to_string()),
    }

    if messages.is_empty() {
        return Err("responses 'input' produced no messages".to_string());
    }
    Ok((messages, images))
}

/// Automatic O(N) shared-prefix breakpoint at the last `<｜User｜>` boundary (>= 256 tokens).
pub fn auto_shared_prefix_breakpoint(
    prompt_ids: &[i32],
    tok: &ModelTokenizer,
    has_images: bool,
    bypass_cache: bool,
) -> u32 {
    if has_images || bypass_cache || prompt_ids.len() < 257 {
        return 0;
    }
    let Some(user_id) = tok.special_token_id(USER_TOKEN) else {
        return 0;
    };
    for (idx, &id) in prompt_ids.iter().enumerate().rev() {
        if id == user_id && idx >= 256 && idx < prompt_ids.len() {
            return idx as u32;
        }
    }
    0
}

fn contains_cache_control(v: &Value) -> bool {
    match v {
        Value::Object(m) => {
            if m.get("cache_control").map_or(false, |cc| cc.is_object()) {
                return true;
            }
            m.values().any(contains_cache_control)
        }
        Value::Array(arr) => arr.iter().any(contains_cache_control),
        _ => false,
    }
}

/// Detect Anthropic `cache_control` markers and compute exact prefix breakpoint offset.
pub fn resolve_anthropic_cache_breakpoint(
    root: &Map<String, Value>,
    conv: &ParsedChatConversation,
    tools: &[ToolDef],
    tool_choice: &ToolChoiceMode,
    thinking_mode: bool,
    reasoning_effort: i32,
    opts: RenderOpts,
    prompt_ids: &[i32],
    tok: &ModelTokenizer,
    bypass_cache: bool,
) -> (bool, u32) {
    let mut has_cc = false;
    let mut bp_msg_count = 0usize;

    if root.get("system").map_or(false, contains_cache_control)
        || root.get("tools").map_or(false, contains_cache_control)
    {
        has_cc = true;
        if conv.has_top_system {
            bp_msg_count = 1;
        }
    }

    if let Some(arr) = root.get("messages").and_then(|v| v.as_array()) {
        for (idx, item) in arr.iter().enumerate() {
            if contains_cache_control(item) {
                has_cc = true;
                bp_msg_count = usize::from(conv.has_top_system) + idx + 1;
            }
        }
    }

    if bypass_cache || !conv.images.is_empty() {
        return (has_cc, 0);
    }

    let mut bp = 0u32;
    if has_cc && bp_msg_count > 0 && bp_msg_count < conv.messages.len() {
        if bp_msg_count == 1 && conv.messages[0].role == ChatRole::System {
            if let Some(user_id) = tok.special_token_id(USER_TOKEN) {
                if let Some(pos) = prompt_ids.iter().position(|&id| id == user_id) {
                    bp = pos as u32;
                }
            }
        } else if let Ok(enc) = encode_messages_1214_with_opts(
            &conv.messages[..bp_msg_count],
            tools,
            tool_choice,
            thinking_mode,
            reasoning_effort,
            false,
            RenderOpts {
                last_user: Some(last_user_index(&conv.messages)),
                ..opts
            },
        ) {
            if let Ok(sub_ids) = tok.encode_prompt(&enc.prompt) {
                let lcp = sub_ids
                    .iter()
                    .zip(prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                bp = lcp as u32;
            }
        }
    }

    if bp == 0 {
        bp = auto_shared_prefix_breakpoint(prompt_ids, tok, false, bypass_cache);
    }
    if (bp as usize) >= prompt_ids.len() {
        bp = 0;
    }
    (has_cc, bp)
}
