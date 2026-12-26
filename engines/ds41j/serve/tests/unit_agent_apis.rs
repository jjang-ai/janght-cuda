//! Exhaustive unit + HTTP integration tests for Production Agent APIs:
//! - O(N) `SpecialTokenTrie` exact parity & linear scaling under adversarial input
//! - Compiled JSON Schema FSM (`properties`, 64-bit `required`, `additionalProperties`,
//!   `integer`, `number`, `boolean`, `null`, `enum`, `array`/`items`, `anyOf`, `$ref`,
//!   thinking-mode passthrough, and 256-slot FNV-1a Bitmask LRU cache)
//! - Stateful `/v1/responses` (`POST`, `previous_response_id`, `404` on miss, `instructions`,
//!   `store: false`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, LRU cap)
//! - Zero-overhead 4 ms Smooth SSE Token Pacer

use janght_serve::api::{handle_http_request, ResponseStore, ServerState, SsePacer, StoredResponse};
use janght_serve::driver::{EngineBackend, EngineDriver};
use janght_serve::ffi::{
    JanghtCapsC, JanghtImageC, JanghtLogitMaskCb, JanghtTelemetryC, JanghtTokenEventC, SubmitSpec,
    JANGHT_CAPI_VERSION, JANGHT_STOP_EOS,
};
use janght_serve::http::ParsedHttpRequest;
use janght_serve::json_fsm::{
    parse_response_format, BitmaskLruCache, CompiledSchema, ConstrainedMasker, JsonFsm,
};
use janght_serve::tokenizer::ModelTokenizer;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

#[test]
fn test_special_token_trie_parity_and_linear_dos_resistance() {
    let tok = ModelTokenizer::builtin_fallback();
    let sample = "<｜begin▁of▁sentence｜>Hello <think>plan</think> <｜Assistant｜>done<｜end▁of▁sentence｜>";
    let ids = tok.encode_with_specials(sample);
    assert_eq!(ids[0], tok.bos_token_id());
    assert!(ids.contains(&tok.special_token_id("<think>").unwrap()));
    assert!(ids.contains(&tok.special_token_id("</think>").unwrap()));
    assert!(ids.contains(&tok.special_token_id("<｜Assistant｜>").unwrap()));
    assert_eq!(*ids.last().unwrap(), tok.eos_token_id());
    assert_eq!(tok.decode(&ids), sample);

    // Adversarial 100 KB input repeating '<' (first byte of nearly every special token!)
    let mut adv = "<".repeat(100_000);
    adv.push_str("<think>ok</think>");
    let t0 = Instant::now();
    let adv_ids = tok.encode_with_specials(&adv);
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(500),
        "O(N) SpecialTokenTrie took too long on 100KB adversarial input: {elapsed:?}"
    );
    assert_eq!(tok.decode(&adv_ids), adv);
}

#[test]
fn test_json_schema_fsm_full_feature_matrix_and_lru_cache() {
    let schema_val = json!({
        "type": "object",
        "$defs": {
            "tag": { "type": "string" }
        },
        "properties": {
            "name": { "type": "string" },
            "age": { "type": "integer" },
            "score": { "type": "number" },
            "active": { "type": "boolean" },
            "role": { "enum": ["admin", "user", "guest"] },
            "extra": { "anyOf": [{ "type": "integer" }, { "type": "null" }] },
            "tags": { "type": "array", "items": { "$ref": "#/$defs/tag" }, "minItems": 1, "maxItems": 3 }
        },
        "required": ["name", "age", "role"],
        "additionalProperties": false
    });
    let compiled = CompiledSchema::compile(&schema_val).unwrap();
    let fsm = JsonFsm::new(Arc::clone(&compiled));

    // Valid full objects
    assert!(fsm.validates_full(
        r#"{"name":"Ada","age":36,"role":"admin","score":9.5e1,"active":true,"extra":null,"tags":["ml","gpu"]}"#
    ));
    assert!(fsm.validates_full(r#"{"age":-42,"role":"user","name":"Bob","extra":7}"#));

    // Missing required key (`role`)
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":36}"#));
    // Disallowed additionalProperties
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":36,"role":"admin","bogus":1}"#));
    // Duplicate key rejected when additionalProperties: false
    assert!(!fsm.validates_full(r#"{"name":"Ada","name":"Ada","age":36,"role":"admin"}"#));
    // Float in `integer` field rejected
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":36.5,"role":"admin"}"#));
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":1e2,"role":"admin"}"#));
    // Enum mismatch rejected
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":36,"role":"superuser"}"#));
    // anyOf violation rejected (string not in integer|null)
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":36,"role":"user","extra":"nope"}"#));
    // minItems / maxItems enforced
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":36,"role":"user","tags":[]}"#));
    assert!(!fsm.validates_full(r#"{"name":"Ada","age":36,"role":"user","tags":["a","b","c","d"]}"#));

    // Bitmask LRU cache: verify hit on identical state + thinking-mode passthrough
    let tok = ModelTokenizer::builtin_fallback();
    let cache = Arc::new(BitmaskLruCache::new());
    let vocab_size = 512usize;
    let words = (vocab_size + 63) / 64;

    let mut masker1 = ConstrainedMasker::new(
        Arc::clone(&compiled),
        Arc::clone(&tok),
        Arc::clone(&cache),
        true, // starts in thinking mode
    );
    let mut bits = vec![0u64; words];
    // While inside <think>, masker returns false (unrestricted)
    assert!(!masker1.fill_allowed_bitset(&tok.encode_literal("thinking"), vocab_size, &mut bits));
    // Once </think> closes, JSON constraint activates and only '{' (or whitespace) is allowed!
    let mut gen = tok.encode_literal("thinking");
    gen.push(tok.special_token_id("</think>").unwrap());
    assert!(masker1.fill_allowed_bitset(&gen, vocab_size, &mut bits));
    let brace_id = (b'{' as usize) + 10;
    let letter_a_id = (b'a' as usize) + 10;
    assert_ne!(bits[brace_id >> 6] & (1u64 << (brace_id & 63)), 0);
    assert_eq!(bits[letter_a_id >> 6] & (1u64 << (letter_a_id & 63)), 0);
    assert_eq!(cache.stats(), (0, 1));

    // Second request at the exact same initial JSON state hits the 256-slot FNV-1a LRU!
    let mut masker2 = ConstrainedMasker::new(
        Arc::clone(&compiled),
        Arc::clone(&tok),
        Arc::clone(&cache),
        false,
    );
    let mut bits2 = vec![0u64; words];
    assert!(masker2.fill_allowed_bitset(&[], vocab_size, &mut bits2));
    assert_eq!(bits, bits2);
    assert_eq!(cache.stats(), (1, 1));
}

#[test]
fn test_parse_response_format_chat_and_responses() {
    let r1 = json!({"response_format": {"type": "json_object"}});
    let s1 = parse_response_format(r1.as_object().unwrap()).unwrap().unwrap();
    assert!(JsonFsm::new(s1).validates_full(r#"{"a":1,"b":[true,null]}"#));

    let r2 = json!({
        "text": {
            "format": {
                "type": "json_schema",
                "name": "reply",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}
            }
        }
    });
    let s2 = parse_response_format(r2.as_object().unwrap()).unwrap().unwrap();
    assert!(JsonFsm::new(Arc::clone(&s2)).validates_full(r#"{"ok":true}"#));
    assert!(!JsonFsm::new(s2).validates_full(r#"{"ok":"yes"}"#));
}

struct RecordingBackend {
    tok: Arc<ModelTokenizer>,
    prompts: Mutex<Vec<Vec<i32>>>,
    next_reply: Mutex<String>,
    active: Mutex<HashMap<u64, Vec<i32>>>,
    constrained_calls: Mutex<usize>,
    /// `(span_start, span_len)` of the pictures of each request.
    pictures: Mutex<Vec<Vec<(u32, u32)>>>,
    /// Bytes the mask let each constrained reply begin with.
    first_bytes: Mutex<Vec<Vec<u8>>>,
}

impl RecordingBackend {
    fn new(tok: Arc<ModelTokenizer>, reply: &str) -> Arc<Self> {
        Arc::new(Self {
            tok,
            prompts: Mutex::new(Vec::new()),
            next_reply: Mutex::new(reply.to_string()),
            active: Mutex::new(HashMap::new()),
            constrained_calls: Mutex::new(0),
            pictures: Mutex::new(Vec::new()),
            first_bytes: Mutex::new(Vec::new()),
        })
    }
}

impl EngineBackend for RecordingBackend {
    fn caps(&self) -> JanghtCapsC {
        let mut c = JanghtCapsC::default();
        c.abi_version = JANGHT_CAPI_VERSION;
        c.struct_size = std::mem::size_of::<JanghtCapsC>() as u32;
        c.max_ctx_len = 8192;
        c.max_slots = 4;
        c
    }

    fn submit(
        &self,
        spec: &SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
    ) -> Result<u32, i32> {
        self.pictures.lock().unwrap().push(images.iter().map(|i| (i.span_start, i.span_len)).collect());
        self.prompts.lock().unwrap().push(prompt_tokens.to_vec());
        let reply = self.next_reply.lock().unwrap().clone();
        let mut ids = self.tok.encode_literal(&reply);
        ids.push(self.tok.eos_token_id());
        self.active.lock().unwrap().insert(spec.request_id, ids);
        Ok(0)
    }

    fn submit_constrained(
        &self,
        spec: &SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
        mask_cb: Option<JanghtLogitMaskCb>,
        mask_ctx: *mut c_void,
    ) -> Result<u32, i32> {
        if let Some(cb) = mask_cb {
            let mut bits = vec![0u64; 8];
            let rc = unsafe { cb(spec.request_id, std::ptr::null(), 0, bits.as_mut_ptr(), 512, mask_ctx) };
            assert!(rc == 0 || rc == 1);
            *self.constrained_calls.lock().unwrap() += 1;
            let allowed = |b: &u8| (bits[(*b as usize + 10) >> 6] >> ((*b as usize + 10) & 63)) & 1 == 1;
            self.first_bytes.lock().unwrap().push((0..=255u8).filter(allowed).collect());
        }
        self.submit(spec, prompt_tokens, images)
    }

    fn prompt_logprobs(&self, _: &[i32]) -> Result<(Vec<f32>, i32, f32), i32> {
        Err(-4)
    }

    fn cancel(&self, request_id: u64) -> Result<(), i32> {
        self.active.lock().unwrap().remove(&request_id);
        Ok(())
    }

    fn abort_all(&self) -> Result<(), i32> {
        self.active.lock().unwrap().clear();
        Ok(())
    }

    fn step(&self, buf: &mut [JanghtTokenEventC]) -> Result<usize, i32> {
        let mut g = self.active.lock().unwrap();
        let mut n = 0usize;
        let rids: Vec<u64> = g.keys().copied().collect();
        for rid in rids {
            if n >= buf.len() {
                break;
            }
            if let Some(q) = g.get_mut(&rid) {
                let tid = q.remove(0);
                let fin = q.is_empty();
                buf[n] = JanghtTokenEventC {
                    request_id: rid,
                    token_id: tid,
                    finished: u8::from(fin),
                    stop_reason: if fin { JANGHT_STOP_EOS } else { 0 },
                    from_sam: 0,
                    reserved: 0,
                };
                n += 1;
                if fin {
                    g.remove(&rid);
                }
            }
        }
        Ok(n)
    }

    fn read_telemetry(&self) -> Result<JanghtTelemetryC, i32> {
        Ok(JanghtTelemetryC {
            active_slots: self.active.lock().unwrap().len() as u32,
            ..Default::default()
        })
    }
}

async fn send_req(
    st: &Arc<ServerState>,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, String) {
    let raw_body = body.map(|b| serde_json::to_vec(b).unwrap()).unwrap_or_default();
    let req = ParsedHttpRequest {
        method: method.to_string(),
        path: path.to_string(),
        headers: vec![("host".to_string(), "127.0.0.1:8080".to_string())],
        body: raw_body,
    };
    let (mut client, mut server) = UnixStream::pair().unwrap();
    let st_c = Arc::clone(st);
    let h = tokio::spawn(async move {
        handle_http_request(&st_c, &req, &mut server).await;
        let _ = server.shutdown().await;
    });
    let mut raw = Vec::new();
    client.read_to_end(&mut raw).await.unwrap();
    h.await.unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_part) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (code, body_part.to_string())
}

#[tokio::test]
async fn test_stateful_responses_chain_get_delete_store_and_404() {
    let tok = ModelTokenizer::builtin_fallback();
    let backend = RecordingBackend::new(Arc::clone(&tok), "My name is Ada.");
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);

    // 1. Unknown previous_response_id -> 404 response_not_found
    let (c, b) = send_req(
        &st,
        "POST",
        "/v1/responses",
        Some(&json!({"input": "hi", "previous_response_id": "resp_missing"})),
    )
    .await;
    assert_eq!(c, 404);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["error"]["code"], "response_not_found");

    // 2. Turn 1 with instructions + store=true (default) + json_schema
    *backend.next_reply.lock().unwrap() = r#"{"ok":true}"#.to_string();
    let (c1, b1) = send_req(
        &st,
        "POST",
        "/v1/responses",
        Some(&json!({
            "instructions": "Be brief.",
            "input": "First turn",
            "reasoning": {"effort": "none"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}
                }
            }
        })),
    )
    .await;
    assert_eq!(c1, 200, "{b1}");
    let v1: Value = serde_json::from_str(&b1).unwrap();
    let id1 = v1["id"].as_str().unwrap().to_string();
    assert_eq!(v1["instructions"], "Be brief.");
    assert_eq!(*backend.constrained_calls.lock().unwrap(), 1);

    // 3. GET /v1/responses/{id1} returns stored response verbatim
    let (cg, bg) = send_req(&st, "GET", &format!("/v1/responses/{id1}"), None).await;
    assert_eq!(cg, 200);
    assert_eq!(serde_json::from_str::<Value>(&bg).unwrap(), v1);

    // 4. Turn 2 chained via previous_response_id includes Turn 1 user + assistant + instructions!
    *backend.next_reply.lock().unwrap() = "Turn two answer".to_string();
    let (c2, b2) = send_req(
        &st,
        "POST",
        "/v1/responses",
        Some(&json!({
            "previous_response_id": id1,
            "input": "Second turn",
            "reasoning": {"effort": "none"},
            "store": false
        })),
    )
    .await;
    assert_eq!(c2, 200, "{b2}");
    let v2: Value = serde_json::from_str(&b2).unwrap();
    let id2 = v2["id"].as_str().unwrap().to_string();
    assert_eq!(v2["previous_response_id"], id1);
    let prompts = backend.prompts.lock().unwrap();
    let p2_text = tok.decode(&prompts[1]);
    assert!(p2_text.contains("Be brief."), "{p2_text}");
    assert!(p2_text.contains("First turn"), "{p2_text}");
    assert!(p2_text.contains(r#"{"ok":true}"#), "{p2_text}");
    assert!(p2_text.contains("Second turn"), "{p2_text}");

    // 5. store=false -> GET returns 404
    let (cg2, _) = send_req(&st, "GET", &format!("/v1/responses/{id2}"), None).await;
    assert_eq!(cg2, 404);

    // 6. DELETE /v1/responses/{id1} -> 200 then 404 on second GET/DELETE
    let (cd, bd) = send_req(&st, "DELETE", &format!("/v1/responses/{id1}"), None).await;
    assert_eq!(cd, 200);
    let vd: Value = serde_json::from_str(&bd).unwrap();
    assert_eq!(vd["deleted"], true);
    assert_eq!(vd["object"], "response.deleted");
    assert_eq!(send_req(&st, "GET", &format!("/v1/responses/{id1}"), None).await.0, 404);
    assert_eq!(send_req(&st, "DELETE", &format!("/v1/responses/{id1}"), None).await.0, 404);

    drv.shutdown();
}

#[test]
fn test_response_store_lru_bounds() {
    let store = ResponseStore::new();
    for i in 0..300usize {
        store.insert(StoredResponse {
            id: format!("resp_{i}"),
            response_json: json!({"id": format!("resp_{i}")}),
            clean_messages: Vec::new(),
            images: Vec::new(),
            instructions: None,
            approx_bytes: 1024,
        });
    }
    assert_eq!(store.len(), 256);
    assert!(store.get("resp_0").is_none());
    assert!(store.get("resp_299").is_some());
}

#[tokio::test]
async fn test_sse_pacer_zero_overhead_idle_and_smooth_under_prefill() {
    let mut pacer = SsePacer::new(Duration::from_millis(5));
    // Idle (active_prefills == 0): 100 calls take < 2 ms total
    let t0 = Instant::now();
    for _ in 0..100 {
        pacer.pace_before_delta(0).await;
    }
    assert!(t0.elapsed() < Duration::from_millis(5), "idle pacer added latency: {:?}", t0.elapsed());

    // Active prefill: Token 0 immediate, next 3 tokens paced (~15 ms)
    let mut active_pacer = SsePacer::new(Duration::from_millis(5));
    let t1 = Instant::now();
    active_pacer.pace_before_delta(1).await; // Token 0: immediate
    assert!(t1.elapsed() < Duration::from_millis(4));
    for _ in 0..3 {
        active_pacer.pace_before_delta(1).await;
    }
    assert!(t1.elapsed() >= Duration::from_millis(12), "active pacer did not pace: {:?}", t1.elapsed());
}

#[test]
fn test_json_fsm_never_ends_after_a_comma() {
    let parse = |v: Value| parse_response_format(v.as_object().unwrap()).unwrap().unwrap();
    let any = parse(json!({"response_format": {"type": "json_object"}}));
    let schema = parse(json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "array", "items": {"type": "integer"}, "maxItems": 3}
        },
        "required": ["a"],
        "additionalProperties": false
    }}}}));
    for text in [
        r#"{"a":1}"#, r#"{"a":1,"b":[]}"#, r#"{"a":1,"b":[1]}"#, r#"{"a":1,"b":[1, 2]}"#, r#"{ "a" : 1 , "b" : [ ] }"#,
        r#"{"a":1,}"#, r#"{"a":1, }"#, r#"{"b":[1],"a":1,}"#, r#"{"a":1,"b":[1,]}"#, r#"{"a":1,"b":[1,2, ]}"#,
        r#"{,"a":1}"#, r#"{"a":1,"b":[,]}"#, r#"{"a":1,,"b":[]}"#,
    ] {
        let valid = serde_json::from_str::<Value>(text).is_ok();
        assert_eq!(JsonFsm::new(Arc::clone(&any)).validates_full(text), valid, "json_object: {text}");
        assert_eq!(JsonFsm::new(Arc::clone(&schema)).validates_full(text), valid, "json_schema: {text}");
    }
}

#[test]
fn test_recursive_schema_is_compiled_once_and_enforced_at_any_depth() {
    // An expression tree: each of the 12 kinds of node has two children of the same type.
    let kinds: Vec<Value> = (0..12)
        .map(|i| {
            json!({
                "type": "object",
                "properties": {
                    "op": {"const": format!("op{i}")},
                    "l": {"$ref": "#/$defs/expr"},
                    "r": {"$ref": "#/$defs/expr"}
                },
                "required": ["op", "l", "r"],
                "additionalProperties": false
            })
        })
        .chain([json!({"type": "integer"})])
        .collect();
    let schema = CompiledSchema::compile(&json!({"$ref": "#/$defs/expr", "$defs": {"expr": {"anyOf": kinds}}})).unwrap();
    assert!(schema.nodes.len() < 100, "{} nodes", schema.nodes.len());
    let nest = |leaf: &str| {
        (0..10).fold(leaf.to_string(), |e, i| format!("{{\"op\":\"op{i}\",\"l\":1,\"r\":{e}}}"))
    };
    let fsm = JsonFsm::new(schema);
    assert!(fsm.validates_full(&nest("7")));
    assert!(!fsm.validates_full(&nest("\"7\"")));
    assert!(!fsm.validates_full(&nest("{}")));

    // Unions that lead back to each other without a value in between.
    let loops = CompiledSchema::compile(&json!({
        "$ref": "#/$defs/a",
        "$defs": {
            "a": {"anyOf": [{"type": "array", "items": {"$ref": "#/$defs/b"}}, {"$ref": "#/$defs/b"}]},
            "b": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "null"}]}
        }
    }));
    let fsm = JsonFsm::new(loops.unwrap());
    assert!(fsm.validates_full("[null,[[],null]]") && fsm.validates_full("null"));
    assert!(!fsm.validates_full("[1]"));
}

#[test]
fn test_schema_leaves_room_for_a_tool_call() {
    let schema = CompiledSchema::compile(&json!({"type": "object", "properties": {"ok": {"type": "boolean"}}}));
    let schema = schema.unwrap();
    let tok = ModelTokenizer::builtin_fallback();
    let vocab = 129_280usize;
    let dsml = tok.special_token_id("｜DSML｜").unwrap();
    let encode = |text: &str| {
        let mut ids = Vec::new();
        for (i, part) in text.split("｜DSML｜").enumerate() {
            if i > 0 {
                ids.push(dsml);
            }
            ids.extend_from_slice(&tok.encode_literal(part));
        }
        ids
    };
    // Index of the first token of `reply` that the mask forbids.
    let refused = |reply: &str, thinking: bool, tools: bool| {
        let cache = Arc::new(BitmaskLruCache::new());
        let mut m = ConstrainedMasker::new(Arc::clone(&schema), Arc::clone(&tok), cache, thinking).with_tools(tools);
        let ids = encode(reply);
        let mut bits = vec![0u64; vocab.div_ceil(64)];
        let think_end = if thinking { reply.find("</think>").unwrap() + "</think>".len() } else { 0 };
        (0..ids.len()).find(|&i| {
            let masked = m.fill_allowed_bitset(&ids[..i], vocab, &mut bits);
            assert!(masked || tools || i < think_end, "unmasked at {i}: {reply}");
            masked && (bits[ids[i] as usize >> 6] >> (ids[i] as usize & 63)) & 1 == 0
        })
    };

    let call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    for reply in [call.to_string(), format!("\n\n{call}")] {
        assert_eq!(refused(&reply, false, true), None, "{reply}");
        assert!(refused(&reply, false, false).is_some(), "no tools, no call: {reply}");
    }
    let thought = format!("let me look: {{ </think>\n\n{call}");
    assert_eq!(refused(&thought, true, true), None);
    for tools in [false, true] {
        assert_eq!(refused("{\"ok\": true}", false, tools), None);
        assert_eq!(refused("hello", false, tools), Some(0));
        assert_eq!(refused("{\"ok\": 1}", false, tools), Some(7));
        assert_eq!(refused("{<｜DSML｜ calls>", false, tools), Some(1));
        assert_eq!(refused("｜DSML｜", false, tools), Some(0));
    }
    // Once the tag has begun it must be finished.
    assert_eq!(refused("<{", false, true), Some(1));
    assert_eq!(refused("<｜DSML｜ invoke", false, true), Some(3));
    // After the calls the reply is over. After a block without a call it still has to be the JSON.
    let empty = "<｜DSML｜ calls></｜DSML｜ calls>";
    assert_eq!(refused(&format!("{call}not JSON"), false, true), Some(encode(call).len()));
    assert_eq!(refused(&format!("{empty}not JSON"), false, true), Some(encode(empty).len()));
    assert_eq!(refused(&format!("{empty}{{\"ok\": true}}"), false, true), None);
    // A closing tag inside a value is text.
    let quoted = "<｜DSML｜ parameter name=\"p\" string=\"true\">é</｜DSML｜ calls> x</｜DSML｜ parameter>";
    let quoted = call.replace("\"f\">\n", &format!("\"f\">\n{quoted}\n"));
    assert_eq!(refused(&quoted, false, true), None);
}

#[test]
fn test_long_chains_of_refs() {
    // `end` is reached through 20,000 `$ref`s, on a thread with a small stack.
    let chain = |link: fn(Value) -> Value| {
        let mut defs = serde_json::Map::new();
        for i in 0..20_000 {
            defs.insert(format!("d{i}"), link(json!({"$ref": format!("#/$defs/d{}", i + 1)})));
        }
        defs.insert("d20000".to_string(), json!({"type": "integer"}));
        json!({"$ref": "#/$defs/d0", "$defs": defs})
    };
    let aliases = chain(|next| next);
    let unions = chain(|next| json!({"anyOf": [next, {"type": "null"}]}));
    let check = move || {
        let fsm = JsonFsm::new(CompiledSchema::compile(&aliases).unwrap());
        assert!(fsm.validates_full("7") && !fsm.validates_full("true"));
        assert!(CompiledSchema::compile(&unions).unwrap_err().contains("too many nested unions"));
    };
    std::thread::Builder::new().stack_size(256 << 10).spawn(check).unwrap().join().unwrap();
}

#[tokio::test]
async fn test_tools_with_response_format_may_begin_a_call() {
    let tok = ModelTokenizer::builtin_fallback();
    let backend = RecordingBackend::new(Arc::clone(&tok), "{}");
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);
    let format = json!({"type": "json_object"});
    let tools = json!([{"type": "function", "name": "f", "parameters": {"type": "object"}}]);
    for (choice, may_call) in [("auto", true), ("none", false)] {
        let chat = json!({
            "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none",
            "response_format": format, "tools": tools, "tool_choice": choice
        });
        let resp = json!({
            "input": "hi", "reasoning": {"effort": "none"}, "text": {"format": format},
            "tools": tools, "tool_choice": choice
        });
        for (path, body) in [("/v1/chat/completions", chat), ("/v1/responses", resp)] {
            assert_eq!(send_req(&st, "POST", path, Some(&body)).await.0, 200);
            let first = backend.first_bytes.lock().unwrap().pop().unwrap();
            assert!(first.contains(&b'{') && !first.contains(&b'a'), "{path} {choice}");
            assert_eq!(first.contains(&b'<'), may_call, "{path} {choice}");
        }
    }
    drv.shutdown();
}

#[tokio::test]
async fn test_chained_responses_keep_the_pictures_of_earlier_turns() {
    use base64::Engine as _;
    let picture = |w: u32, h: u32| {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(w, h).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
        json!({"type": "input_image", "image_url": format!("data:image/png;base64,{b64}")})
    };
    let tok = ModelTokenizer::builtin_fallback();
    let backend = RecordingBackend::new(Arc::clone(&tok), "A cat.");
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), true, false, None, None);
    for stream in [false, true] {
        let mut prev = Value::Null;
        backend.pictures.lock().unwrap().clear();
        backend.prompts.lock().unwrap().clear();
        for content in [
            json!([{"type": "input_text", "text": "What is this?"}, picture(64, 64)]),
            json!([{"type": "input_text", "text": "What colour?"}]),
            json!([{"type": "input_text", "text": "And this?"}, picture(128, 32)]),
        ] {
            let body = json!({
                "input": [{"role": "user", "content": content}], "previous_response_id": prev,
                "reasoning": {"effort": "none"}, "stream": stream
            });
            let (code, text) = send_req(&st, "POST", "/v1/responses", Some(&body)).await;
            assert_eq!(code, 200, "{text}");
            let last = text.lines().rev().find(|l| l.contains("resp_ds41_")).unwrap();
            let v: Value = serde_json::from_str(last.trim_start_matches("data: ")).unwrap();
            prev = if stream { v["response"]["id"].clone() } else { v["id"].clone() };
        }
        let pictures = backend.pictures.lock().unwrap().clone();
        assert_eq!(pictures.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1, 2], "stream={stream}");
        assert_eq!(pictures[0], pictures[1]);
        assert_eq!(pictures[0][0], pictures[2][0]);
        for (prompt, spans) in backend.prompts.lock().unwrap().iter().zip(&pictures) {
            let places = prompt.iter().filter(|&&t| t == tok.image_token_id()).count();
            assert_eq!(places, spans.iter().map(|s| s.1 as usize).sum::<usize>());
        }
    }
    drv.shutdown();
}

#[tokio::test]
async fn test_chained_responses_keep_developer_messages_next_to_instructions() {
    let tok = ModelTokenizer::builtin_fallback();
    let backend = RecordingBackend::new(Arc::clone(&tok), "ok");
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);
    let turns = [
        (json!("Be brief."), "Rule one.", "First turn"),
        (Value::Null, "Rule two.", "Second turn"),
        (json!("Be verbose."), "Rule three.", "Third turn"),
    ];
    let mut prev = Value::Null;
    for (instructions, rule, text) in turns {
        let body = json!({
            "instructions": instructions, "previous_response_id": prev, "reasoning": {"effort": "none"},
            "input": [{"role": "developer", "content": rule}, {"role": "user", "content": text}]
        });
        let (code, b) = send_req(&st, "POST", "/v1/responses", Some(&body)).await;
        assert_eq!(code, 200, "{b}");
        prev = serde_json::from_str::<Value>(&b).unwrap()["id"].clone();
    }
    let prompts: Vec<String> = backend.prompts.lock().unwrap().iter().map(|p| tok.decode(p)).collect();
    let wants: [&[&str]; 3] = [
        &["Be brief.", "Rule one.", "First turn"],
        &["Be brief.", "Rule one.", "First turn", "Rule two.", "Second turn"],
        &["Be verbose.", "Rule one.", "First turn", "Rule two.", "Second turn", "Rule three.", "Third turn"],
    ];
    for (prompt, want) in prompts.iter().zip(wants) {
        let at: Vec<Option<usize>> = want.iter().map(|w| prompt.find(w)).collect();
        assert!(at.iter().all(Option::is_some) && at.windows(2).all(|w| w[0] < w[1]), "{want:?} in {prompt}");
    }
    assert!(!prompts[2].contains("Be brief."), "{}", prompts[2]);
    assert_eq!(prompts[1].matches("Be brief.").count(), 1);
    drv.shutdown();
}

#[tokio::test]
async fn test_chained_tool_results_follow_the_order_of_the_stored_calls() {
    let tok = ModelTokenizer::builtin_fallback();
    let calls = "<｜DSML｜ calls><｜DSML｜ invoke name=\"paris\"></｜DSML｜ invoke><｜DSML｜ invoke name=\"oslo\"></｜DSML｜ invoke></｜DSML｜ calls>";
    let backend = RecordingBackend::new(Arc::clone(&tok), calls);
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);
    let tools = json!([{"type": "function", "name": "paris"}, {"type": "function", "name": "oslo"}]);
    let ask = |input: Value, prev: Value| {
        json!({"input": input, "previous_response_id": prev, "tools": tools, "reasoning": {"effort": "none"}})
    };
    let (_, b) = send_req(&st, "POST", "/v1/responses", Some(&ask(json!("Weather?"), Value::Null))).await;
    let first: Value = serde_json::from_str(&b).unwrap();
    let ids: Vec<&Value> = first["output"].as_array().unwrap().iter().map(|c| &c["call_id"]).collect();
    assert_eq!(ids.len(), 2, "{b}");
    // The second tool was faster.
    let results = json!([
        {"type": "function_call_output", "call_id": ids[1], "output": "snow"},
        {"type": "function_call_output", "call_id": ids[0], "output": "sun"}
    ]);
    let (code, b) = send_req(&st, "POST", "/v1/responses", Some(&ask(results, first["id"].clone()))).await;
    assert_eq!(code, 200, "{b}");
    let prompt = tok.decode(&backend.prompts.lock().unwrap()[1]);
    let at = |s: &str| prompt.find(s).unwrap();
    assert!(at("invoke name=\"paris\"") < at("invoke name=\"oslo\""));
    assert!(at("sun") < at("snow"), "{prompt}");
    drv.shutdown();
}
