//! Exhaustive FFI, EngineDriver, HTTP/1.1 hardening, and full end-to-end API integration tests
//! against `libjanght_mock.{so,dylib}` AND scriptable mock engine backends.

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use image::{ImageBuffer, ImageFormat, Rgb};
use janght_serve::api::{handle_http_request, ServerState};
use janght_serve::cli::default_lib_path;
use janght_serve::driver::{EngineBackend, EngineDriver, TokenBatch, MAX_PENDING_BATCHES};
use janght_serve::ffi::{
    check_live_scaffold_guard, DynamicEngine, EngineOpenParams, JanghtCapsC, JanghtImageC,
    JanghtTelemetryC, JanghtTokenEventC, SubmitSpec, JANGHT_CAPI_VERSION, JANGHT_ERR_BUSY,
    JANGHT_ERR_INTERNAL, JANGHT_ERR_MISSING, JANGHT_FEAT_GLP_STEERING, JANGHT_FEAT_LOSSLESS_0ULP,
    JANGHT_FEAT_SAM_DRAFT, JANGHT_FEAT_VISION_1214, JANGHT_GLP_POST_RESIDUAL,
    JANGHT_GLP_PRE_ENGRAM_FOLD, JANGHT_STOP_EOS, JANGHT_STOP_LIMIT, JANGHT_STOP_NONE,
};
use janght_serve::http::{
    answer_read_error, is_valid_loopback_host_header, read_http_request, write_all_deadline, HttpConnGuard,
    HttpReadError, MAX_REQ_BYTES, READ_TIMEOUT,
};
use janght_serve::tokenizer::ModelTokenizer;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

fn open_mock_engine(max_slots: u32, max_ctx: u32, vision: bool, glp_path: Option<String>, glp_alpha: Option<f32>) -> Arc<DynamicEngine> {
    let params = EngineOpenParams {
        lib_path: default_lib_path(),
        rank: 0,
        world_size: 1,
        max_ctx_len: max_ctx,
        kv_pool_tokens: max_ctx,
        max_slots,
        min_free_ram_mib: 1024,
        enable_prefix_reuse: true,
        enable_sam_draft: true,
        enable_adaptive_depth: true,
        enable_prefill_repl: false,
        enable_vision: vision,
        pack_path: None,
        peers: None,
        verbs: None,
        glp_path,
        glp_alpha,
        vision_pack_path: None,
    };
    Arc::new(DynamicEngine::open(&params).expect("failed to open libjanght_mock; run `make -C engines/ds41j/tests/mock`"))
}

fn write_test_glp_gguf(path: &std::path::Path, ver: u32, hook: &str, alpha: f32, layers: usize) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&ver.to_le_bytes());
    b.extend_from_slice(&(layers as u64).to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes()); // 2 KV entries
    // KV 1: glp.hook_point (string type 8)
    let k1 = b"glp.hook_point";
    b.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    b.extend_from_slice(k1);
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&(hook.len() as u64).to_le_bytes());
    b.extend_from_slice(hook.as_bytes());
    // KV 2: glp.alpha_default (f32 type 6)
    let k2 = b"glp.alpha_default";
    b.extend_from_slice(&(k2.len() as u64).to_le_bytes());
    b.extend_from_slice(k2);
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&alpha.to_le_bytes());
    // Tensors: direction.<i>
    for i in 0..layers {
        let name = format!("direction.{i}");
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&1u32.to_le_bytes()); // nd=1
        b.extend_from_slice(&5120u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // dtype
        b.extend_from_slice(&0u64.to_le_bytes()); // offset
    }
    std::fs::write(path, &b).unwrap();
}

async fn dispatch_raw(state: &Arc<ServerState>, raw_http: &[u8]) -> (u16, String, String) {
    let (mut client, mut server) = UnixStream::pair().unwrap();
    let st = Arc::clone(state);
    let srv_task = tokio::spawn(async move {
        match read_http_request(&mut server, MAX_REQ_BYTES, READ_TIMEOUT).await {
            Ok(req) => handle_http_request(&st, &req, &mut server).await,
            Err(HttpReadError::BadRequest(msg)) => {
                let _ = janght_serve::http::write_simple_error(&mut server, 400, msg).await;
            }
            Err(HttpReadError::PayloadTooLarge) => {
                let _ = janght_serve::http::write_simple_error(&mut server, 413, "request payload too large").await;
            }
            Err(HttpReadError::Timeout) => {
                let _ = janght_serve::http::write_simple_error(&mut server, 408, "request read timeout").await;
            }
            Err(HttpReadError::EofOrIo) => {}
        }
        let _ = server.shutdown().await;
    });
    client.write_all(raw_http).await.unwrap();
    let mut resp = Vec::new();
    client.read_to_end(&mut resp).await.unwrap();
    srv_task.await.unwrap();
    let resp_s = String::from_utf8_lossy(&resp).into_owned();
    let (hdr, body) = resp_s.split_once("\r\n\r\n").unwrap_or((&resp_s, ""));
    let status: u16 = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    (status, hdr.to_string(), body.to_string())
}

async fn post_json(state: &Arc<ServerState>, path: &str, body: &Value, extra_hdrs: &str) -> (u16, String, String) {
    let s = body.to_string();
    let raw = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\n{extra_hdrs}Content-Length: {}\r\n\r\n{s}",
        s.len()
    );
    dispatch_raw(state, raw.as_bytes()).await
}

async fn get_path(state: &Arc<ServerState>, path: &str, extra_hdrs: &str) -> (u16, String, String) {
    let raw = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n{extra_hdrs}\r\n");
    dispatch_raw(state, raw.as_bytes()).await
}

/// Scriptable deterministic backend for testing exact token sequences, EOS, tools, faults, and silent prefill.
struct ScriptedBackend {
    caps: JanghtCapsC,
    inner: Mutex<ScriptedInner>,
}

struct ScriptedInner {
    planned_tokens: Vec<i32>,
    end_with_eos: bool,
    step_error_after: Option<usize>,
    silent_steps: usize,
    steps: usize,
    active: HashMap<u64, VecDeque<i32>>,
    cancelled: Vec<u64>,
    busy: bool,
    tokens_per_step: usize,
    emitted: u64,
    accepted: u64,
    spec_steps: u64,
}

impl ScriptedBackend {
    fn new(tokens: Vec<i32>, end_with_eos: bool) -> Arc<Self> {
        let mut caps = JanghtCapsC::default();
        caps.abi_version = JANGHT_CAPI_VERSION;
        caps.struct_size = std::mem::size_of::<JanghtCapsC>() as u32;
        caps.max_ctx_len = 131_072;
        caps.kv_pool_tokens = 131_072;
        caps.max_slots = 16;
        caps.features = JANGHT_FEAT_LOSSLESS_0ULP | JANGHT_FEAT_SAM_DRAFT;
        let name = b"janght-scripted-prod";
        for (i, &b) in name.iter().enumerate() {
            caps.engine_id[i] = b as std::ffi::c_char;
        }
        Arc::new(Self {
            caps,
            inner: Mutex::new(ScriptedInner {
                planned_tokens: tokens,
                end_with_eos,
                step_error_after: None,
                silent_steps: 0,
                steps: 0,
                active: HashMap::new(),
                cancelled: Vec::new(),
                busy: false,
                tokens_per_step: 1,
                emitted: 0,
                accepted: 0,
                spec_steps: 0,
            }),
        })
    }
}

impl EngineBackend for ScriptedBackend {
    fn caps(&self) -> JanghtCapsC {
        self.caps
    }
    fn submit(&self, spec: &SubmitSpec, _prompt: &[i32], _imgs: &[JanghtImageC]) -> Result<u32, i32> {
        let mut g = self.inner.lock().unwrap();
        if g.busy {
            return Err(JANGHT_ERR_BUSY);
        }
        let mut q: VecDeque<i32> = g.planned_tokens.iter().copied().collect();
        if g.end_with_eos {
            q.push_back(1); // EOS
        }
        g.active.insert(spec.request_id, q);
        Ok(0)
    }
    fn prompt_logprobs(&self, _prompt: &[i32]) -> Result<(Vec<f32>, i32, f32), i32> {
        Err(JANGHT_ERR_MISSING)
    }
    fn cancel(&self, request_id: u64) -> Result<(), i32> {
        let mut g = self.inner.lock().unwrap();
        g.cancelled.push(request_id);
        g.active.remove(&request_id);
        Ok(())
    }
    fn abort_all(&self) -> Result<(), i32> {
        self.inner.lock().unwrap().active.clear();
        Ok(())
    }
    fn step(&self, buf: &mut [JanghtTokenEventC]) -> Result<usize, i32> {
        let mut g = self.inner.lock().unwrap();
        g.steps += 1;
        if let Some(lim) = g.step_error_after {
            if g.steps >= lim {
                return Err(JANGHT_ERR_INTERNAL);
            }
        }
        if g.silent_steps > 0 {
            g.silent_steps -= 1;
            std::thread::sleep(Duration::from_millis(5));
            return Ok(0);
        }
        let mut out = 0usize;
        let k_per_step = g.tokens_per_step.max(1);
        let rids: Vec<u64> = g.active.keys().copied().collect();
        for rid in rids {
            for _ in 0..k_per_step {
                if out >= buf.len() {
                    break;
                }
                let next_tok = g.active.get_mut(&rid).and_then(|q| q.pop_front());
                let rem_empty = g.active.get(&rid).map_or(true, |q| q.is_empty());
                match next_tok {
                    Some(tok) => {
                        let is_eos = tok == 1;
                        let fin = is_eos || rem_empty;
                        let stop_reason = if is_eos {
                            JANGHT_STOP_EOS
                        } else if fin {
                            JANGHT_STOP_LIMIT
                        } else {
                            JANGHT_STOP_NONE
                        };
                        buf[out] = JanghtTokenEventC {
                            request_id: rid,
                            token_id: tok,
                            finished: u8::from(fin),
                            stop_reason,
                            from_sam: 0,
                            reserved: 0,
                        };
                        out += 1;
                        g.emitted += 1;
                        g.accepted += 2;
                        g.spec_steps += 1;
                        if fin {
                            g.active.remove(&rid);
                            break;
                        }
                    }
                    None => {
                        buf[out] = JanghtTokenEventC {
                            request_id: rid,
                            token_id: 1,
                            finished: 1,
                            stop_reason: JANGHT_STOP_EOS,
                            from_sam: 0,
                            reserved: 0,
                        };
                        out += 1;
                        g.active.remove(&rid);
                        break;
                    }
                }
            }
        }
        Ok(out)
    }
    fn read_telemetry(&self) -> Result<JanghtTelemetryC, i32> {
        let g = self.inner.lock().unwrap();
        Ok(JanghtTelemetryC {
            steps_total: g.steps as u64,
            draft_tokens_total: g.accepted,
            accepted_tokens_total: g.accepted,
            sam_accepted_total: 0,
            prefix_cache_hits: 0,
            prefix_cache_misses: 0,
            emitted_tokens_total: g.emitted,
            spec_slot_steps_total: g.spec_steps,
            active_slots: g.active.len() as u32,
            kv_used_tokens: 0,
        })
    }
}

#[test]
fn test_ffi_glp_namespace_isolation_and_scaffold_guard() {
    // Scaffold guard
    assert!(check_live_scaffold_guard("janght-mock-v1", "/x/libjanght_mock.so", false).is_err());
    assert!(check_live_scaffold_guard("ds41-bringup-v0.5", "/x/libds41j.so", false).is_err());
    assert!(check_live_scaffold_guard("ds41j-janght-blackwell-tp2", "/x/libds41j.so", false).is_ok());
    assert!(check_live_scaffold_guard("janght-mock-v1", "/x/libjanght_mock.so", true).is_ok());

    // Stock mode
    let stock = open_mock_engine(8, 65536, false, None, None);
    let sc = stock.caps();
    assert_eq!(sc.abi_version, JANGHT_CAPI_VERSION);
    assert_eq!(sc.glp_enabled, 0);
    assert_eq!(sc.glp_active, 0);
    assert_eq!(sc.cache_namespace_id, 0);
    assert_eq!(sc.vision_active, 0);

    // GLP v2 residual_stream_post_layer vs alpha=0 override vs GLP v3 hc_fold_pre_engram + vision
    let p_v2 = std::env::temp_dir().join("janght_test_glp_v2.gguf");
    let p_v3 = std::env::temp_dir().join("janght_test_glp_v3.gguf");
    write_test_glp_gguf(&p_v2, 2, "residual_stream_post_layer", 0.5, 4);
    write_test_glp_gguf(&p_v3, 3, "hc_fold_pre_engram", 1.25, 8);

    let e_v2 = open_mock_engine(4, 65536, false, Some(p_v2.to_string_lossy().into()), None);
    assert_eq!(e_v2.caps().glp_enabled, 1);
    assert_eq!(e_v2.caps().glp_active, 1);
    assert_eq!(e_v2.caps().glp_hook, JANGHT_GLP_POST_RESIDUAL);
    assert_eq!(e_v2.caps().glp_steered_layers, 4);
    assert_ne!(e_v2.caps().cache_namespace_id, 0);
    assert_ne!(e_v2.caps().features & JANGHT_FEAT_GLP_STEERING, 0);

    let e_v2_a0 = open_mock_engine(4, 65536, false, Some(p_v2.to_string_lossy().into()), Some(0.0));
    assert_eq!(e_v2_a0.caps().glp_enabled, 1);
    assert_eq!(e_v2_a0.caps().glp_active, 0);
    assert_ne!(e_v2_a0.caps().cache_namespace_id, 0);
    assert_ne!(e_v2_a0.caps().cache_namespace_id, e_v2.caps().cache_namespace_id);

    let e_v3_vl = open_mock_engine(4, 65536, true, Some(p_v3.to_string_lossy().into()), None);
    assert_eq!(e_v3_vl.caps().glp_hook, JANGHT_GLP_PRE_ENGRAM_FOLD);
    assert_eq!(e_v3_vl.caps().vision_active, 1);
    assert_ne!(e_v3_vl.caps().features & JANGHT_FEAT_VISION_1214, 0);
    assert_ne!(e_v3_vl.caps().cache_namespace_id, e_v2.caps().cache_namespace_id);

    // Fail-closed invalid opens
    let bad_missing = EngineOpenParams {
        lib_path: default_lib_path(),
        rank: 0, world_size: 1, max_ctx_len: 1024, kv_pool_tokens: 1024, max_slots: 4,
        min_free_ram_mib: 1024, enable_prefix_reuse: true, enable_sam_draft: true,
        enable_adaptive_depth: true, enable_prefill_repl: false, enable_vision: false,
        pack_path: None, peers: None, verbs: None,
        glp_path: Some("/nonexistent/glp.gguf".into()), glp_alpha: None, vision_pack_path: None,
    };
    assert!(DynamicEngine::open(&bad_missing).is_err());

    let mut bad_vpack = bad_missing.clone();
    bad_vpack.glp_path = None;
    bad_vpack.vision_pack_path = Some("/tmp/vis".into());
    assert!(DynamicEngine::open(&bad_vpack).is_err());

    let _ = std::fs::remove_file(&p_v2);
    let _ = std::fs::remove_file(&p_v3);
}

#[tokio::test]
async fn test_16_concurrent_requests_lockstep_and_token_batch_inline_wide() {
    // Verify TokenBatch inline (<=8) vs heap (>8)
    let mut tb = TokenBatch::from_single(JanghtTokenEventC { request_id: 7, token_id: 10, ..Default::default() });
    for k in 11..=26 {
        tb.push(JanghtTokenEventC { request_id: 7, token_id: k, ..Default::default() });
    }
    assert_eq!(tb.as_slice().len(), 17);
    assert_eq!(tb.as_slice()[0].token_id, 10);
    assert_eq!(tb.as_slice()[16].token_id, 26);

    // 16 concurrent barrier-synchronized requests against real libjanght_mock.dylib
    let eng = open_mock_engine(16, 65536, false, None, None);
    let driver = EngineDriver::spawn_with_tuning(eng, 2000, 5000);
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::new();
    for i in 0..16usize {
        let d = Arc::clone(&driver);
        let b = Arc::clone(&barrier);
        handles.push(tokio::task::spawn_blocking(move || {
            let prompt_len = 20 + i * 3;
            let prompt: Vec<i32> = (0..prompt_len).map(|k| 40 + (k as i32 % 50)).collect();
            let spec = SubmitSpec {
                max_tokens: 6,
                ..Default::default()
            };
            b.wait();
            let mut ack = d.submit(spec, prompt, Vec::new()).unwrap();
            let mut got = Vec::new();
            while let Some(Ok(batch)) = ack.rx.blocking_recv() {
                for ev in batch.as_slice() {
                    got.push(ev.token_id);
                }
            }
            assert_eq!(got.len(), 6);
            for (k, &tok) in got.iter().enumerate() {
                let expected = 32 + ((prompt_len + k) % 90) as i32;
                assert_eq!(tok, expected, "req {i} pos {k}");
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    let tel = driver.snapshot_telemetry();
    assert_eq!(tel.engine.active_slots, 0);
    assert!(tel.engine.steps_total <= 24, "expected batched lockstep, got {} steps", tel.engine.steps_total);
    driver.shutdown();
    // Late submit after shutdown fails with -6
    assert_eq!(
        driver.submit(SubmitSpec { max_tokens: 1, ..Default::default() }, vec![10], vec![]).err(),
        Some(JANGHT_ERR_INTERNAL)
    );
}

#[tokio::test]
async fn test_http_hardening_host_chunked_100_continue_413_slowloris_auth_and_conncap() {
    // Host validation
    for ok in ["localhost", "LOCALHOST:18899", "127.0.0.1", "127.0.0.1:80", "[::1]", "[::1]:443"] {
        assert!(is_valid_loopback_host_header(ok), "should accept {ok}");
    }
    for bad in ["", "evil.com", "192.168.1.1:80", "localhost:99999", "localhost:abc", "[::2]:80"] {
        assert!(!is_valid_loopback_host_header(bad), "should reject {bad}");
    }

    // HttpConnGuard RAII + panic unwind
    let ctr = Arc::new(AtomicUsize::new(0));
    {
        let _g1 = HttpConnGuard::try_acquire(Arc::clone(&ctr), 1).unwrap();
        assert!(HttpConnGuard::try_acquire(Arc::clone(&ctr), 1).is_none());
    }
    assert_eq!(ctr.load(Ordering::Acquire), 0);
    let ctr2 = Arc::clone(&ctr);
    let _ = std::panic::catch_unwind(move || {
        let _g = HttpConnGuard::try_acquire(ctr2, 1).unwrap();
        panic!("simulated handler panic");
    });
    assert_eq!(ctr.load(Ordering::Acquire), 0);

    // Chunked transfer with RFC 9112 obs-text extension + trailer + 1-byte delivery
    {
        let (mut c, mut s) = UnixStream::pair().unwrap();
        let req_bytes = b"POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:80\r\nTransfer-Encoding: chunked\r\n\r\n4;ext=\x80\xff\r\n{\"pr\r\nb\r\nompt\":\"hi\"}\r\n0\r\nX-Trailer: ok\r\n\r\n";
        let writer = tokio::spawn(async move {
            for b in req_bytes {
                c.write_all(&[*b]).await.unwrap();
            }
            let _ = c.shutdown().await;
        });
        let req = read_http_request(&mut s, MAX_REQ_BYTES, READ_TIMEOUT).await.unwrap();
        writer.await.unwrap();
        assert_eq!(req.body, br#"{"prompt":"hi"}"#);
    }

    // Conflicting CL + TE -> 400; conflicting duplicate CL -> 400; identical duplicate CL -> OK
    for (raw, exp) in [
        (b"POST /x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n".as_slice(),
         HttpReadError::BadRequest("conflicting Content-Length and Transfer-Encoding headers")),
        (b"POST /x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n".as_slice(),
         HttpReadError::BadRequest("conflicting Content-Length headers")),
    ] {
        let (mut c, mut s) = UnixStream::pair().unwrap();
        c.write_all(raw).await.unwrap();
        let _ = c.shutdown().await;
        assert_eq!(read_http_request(&mut s, MAX_REQ_BYTES, READ_TIMEOUT).await.unwrap_err(), exp);
    }
    {
        let (mut c, mut s) = UnixStream::pair().unwrap();
        c.write_all(b"POST /x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2, 2\r\n\r\nhiEXTRA").await.unwrap();
        let _ = c.shutdown().await;
        let req = read_http_request(&mut s, MAX_REQ_BYTES, READ_TIMEOUT).await.unwrap();
        assert_eq!(req.body, b"hi");
    }

    // Expect: 100-continue sent on valid request, skipped on 413
    {
        let (mut c, mut s) = UnixStream::pair().unwrap();
        let reader = tokio::spawn(async move {
            read_http_request(&mut s, 1024, READ_TIMEOUT).await
        });
        c.write_all(b"POST /x HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n").await.unwrap();
        let mut resp = [0u8; 64];
        let n = c.read(&mut resp).await.unwrap();
        assert!(std::str::from_utf8(&resp[..n]).unwrap().starts_with("HTTP/1.1 100 Continue"));
        c.write_all(b"{}").await.unwrap();
        let req = reader.await.unwrap().unwrap();
        assert_eq!(req.body, b"{}");
    }
    {
        let (mut c, mut s) = UnixStream::pair().unwrap();
        c.write_all(b"POST /x HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 999999999\r\n\r\n").await.unwrap();
        let err = read_http_request(&mut s, 1024, READ_TIMEOUT).await.unwrap_err();
        assert_eq!(err, HttpReadError::PayloadTooLarge);
    }

    // Slowloris total timeout
    {
        let (mut c, mut s) = UnixStream::pair().unwrap();
        c.write_all(b"POST /x HTTP/1.1\r\n").await.unwrap();
        let err = read_http_request(&mut s, 1024, Duration::from_millis(80)).await.unwrap_err();
        assert_eq!(err, HttpReadError::Timeout);
        drop(c);
    }

    // Auth & Host guard & CORS E2E
    let eng = open_mock_engine(4, 65536, false, None, None);
    let drv = EngineDriver::spawn_with_tuning(eng, 0, 0);
    let st = ServerState::new(Arc::clone(&drv), ModelTokenizer::builtin_fallback(), false, false, Some("secret123".into()), None);

    // OPTIONS CORS exempt from auth
    let (code, hdr, _) = dispatch_raw(&st, b"OPTIONS /v1/chat/completions HTTP/1.1\r\n\r\n").await;
    assert_eq!(code, 204);
    assert!(hdr.contains("Access-Control-Allow-Origin: *"));
    assert!(hdr.contains("Access-Control-Allow-Headers: Authorization, Content-Type, X-API-Key"));
    // Browser SDKs send headers of their own; the browser blocks the request unless each is allowed
    let ask = "authorization,content-type,x-stainless-lang,anthropic-dangerous-direct-browser-access";
    let (code, hdr, _) = dispatch_raw(
        &st,
        format!("OPTIONS /v1/messages HTTP/1.1\r\nAccess-Control-Request-Headers: {ask}\r\n\r\n").as_bytes(),
    )
    .await;
    assert_eq!(code, 204);
    assert!(hdr.contains(&format!("Access-Control-Allow-Headers: {ask}\r\n")), "{hdr}");
    // /health & /metrics exempt from auth
    let (code, _, body) = get_path(&st, "/health", "").await;
    assert_eq!(code, 200);
    assert!(body.contains("ok"));
    let (code, _, metrics) = get_path(&st, "/metrics", "").await;
    assert_eq!(code, 200);
    assert!(metrics.contains("ds41_steps_total"));
    assert!(metrics.contains("ds41_queue_depth"));
    // Protected route rejects missing/wrong key (401), accepts Bearer & x-api-key
    let (code, _, _) = get_path(&st, "/v1/models", "").await;
    assert_eq!(code, 401);
    let (code, _, _) = get_path(&st, "/v1/models", "Authorization: Bearer wrong\r\n").await;
    assert_eq!(code, 401);
    let (code, _, _) = get_path(&st, "/v1/models", "Authorization: Bearer secret123\r\n").await;
    assert_eq!(code, 200);
    let (code, _, _) = get_path(&st, "/v1/models", "x-api-key: secret123\r\n").await;
    assert_eq!(code, 200);
    // POST missing Host -> 400, evil Host -> 403
    let (code, _, _) = dispatch_raw(&st, b"POST /tokenize HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}").await;
    assert_eq!(code, 400);
    let (code, _, _) = dispatch_raw(&st, b"POST /tokenize HTTP/1.1\r\nHost: evil.com\r\nContent-Length: 2\r\n\r\n{}").await;
    assert_eq!(code, 403);
    drv.shutdown();
}

#[tokio::test]
async fn test_all_endpoints_unified_parity_openai_responses_anthropic_completions_tokenize_vl() {
    let eng = open_mock_engine(8, 65536, true, None, None);
    let drv = EngineDriver::spawn_with_tuning(eng, 0, 0);
    let tok = ModelTokenizer::builtin_fallback();
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), true, false, None, Some("my-janght-model".into()));

    // 1. /v1/models and /v1/models/{id}
    let (c, _, b) = get_path(&st, "/v1/models", "").await;
    assert_eq!(c, 200);
    let mv: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(mv["data"][0]["id"], "my-janght-model");
    let (c, _, _) = get_path(&st, "/v1/models/my-janght-model", "").await;
    assert_eq!(c, 200);
    let (c, _, _) = get_path(&st, "/v1/models/does-not-exist", "").await;
    assert_eq!(c, 404);

    // 2. /health_generate
    let (c, _, b) = get_path(&st, "/health_generate", "").await;
    assert_eq!(c, 200);
    assert!(b.contains("ok"));

    // 3. /tokenize (add_special_tokens false vs true)
    let (c, _, b) = post_json(&st, "/tokenize", &json!({"prompt": "abc", "add_special_tokens": false}), "").await;
    assert_eq!(c, 200);
    let tv: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(tv["count"], 3);
    let (c, _, b) = post_json(&st, "/tokenize", &json!({"prompt": "abc"}), "").await;
    assert_eq!(c, 200);
    let tv2: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(tv2["count"], 4);
    assert_eq!(tv2["tokens"][0], 0);

    // 4. /v1/completions: token-ID streaming + cache_salt cold/warm/cold + echo/logprobs NLL
    let p_ids = vec![0, 42, 43, 44, 45];
    let (c, _, b1) = post_json(&st, "/v1/completions", &json!({
        "prompt": p_ids, "max_tokens": 4, "cache_salt": "ns-A"
    }), "").await;
    assert_eq!(c, 200);
    let v1: Value = serde_json::from_str(&b1).unwrap();
    assert_eq!(v1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    let (c, _, b2) = post_json(&st, "/v1/completions", &json!({
        "prompt": p_ids, "max_tokens": 4, "prompt_cache_key": "ns-A"
    }), "").await;
    assert_eq!(c, 200);
    let v2: Value = serde_json::from_str(&b2).unwrap();
    assert_eq!(v2["usage"]["prompt_tokens_details"]["cached_tokens"], 5);

    let (c, _, b3) = post_json(&st, "/v1/completions", &json!({
        "prompt": p_ids, "max_tokens": 4, "prompt_cache_key": "ns-B"
    }), "").await;
    assert_eq!(c, 200);
    let v3: Value = serde_json::from_str(&b3).unwrap();
    assert_eq!(v3["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // cache_prompt: false bypasses cache
    let (c, _, b4) = post_json(&st, "/v1/completions", &json!({
        "prompt": p_ids, "max_tokens": 4, "prompt_cache_key": "ns-A", "cache_prompt": false
    }), "").await;
    assert_eq!(c, 200);
    let v4: Value = serde_json::from_str(&b4).unwrap();
    assert_eq!(v4["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // echo + logprobs prompt NLL
    let (c, _, bnll) = post_json(&st, "/v1/completions", &json!({
        "prompt": "hello", "echo": true, "logprobs": 1, "prompt_logprobs": 1
    }), "").await;
    assert_eq!(c, 200);
    let vnll: Value = serde_json::from_str(&bnll).unwrap();
    let tlps = vnll["choices"][0]["logprobs"]["token_logprobs"].as_array().unwrap();
    assert!(tlps[0].is_null());
    assert!(tlps[1].as_f64().unwrap() < 0.0);
    assert!(vnll["choices"][0]["prompt_logprobs"].is_array());

    // 5. /v1/chat/completions (extended sampling + prefix:true + streaming)
    let (c, _, b) = post_json(&st, "/v1/chat/completions", &json!({
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Start: ", "prefix": true}
        ],
        "max_tokens": 8,
        "temperature": 0.6, "top_p": 0.9, "top_k": 40, "min_p": 0.05,
        "repetition_penalty": 1.1, "presence_penalty": 0.1, "frequency_penalty": 0.1
    }), "").await;
    assert_eq!(c, 200);
    let cv: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(cv["usage"]["completion_tokens"], 8);

    // 6. /v1/responses (JSON & SSE with instructions, tools, function_call, function_call_output)
    let resp_req = json!({
        "instructions": "Be terse.",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check weather"}]},
            {"type": "function_call", "name": "weather", "arguments": "{\"city\":\"NYC\"}"},
            {"type": "function_call_output", "output": "72F sunny"}
        ],
        "max_output_tokens": 6,
        "reasoning": {"effort": "low"}
    });
    let (c, _, br) = post_json(&st, "/v1/responses", &resp_req, "").await;
    assert_eq!(c, 200);
    let rv: Value = serde_json::from_str(&br).unwrap();
    assert_eq!(rv["object"], "response");
    assert_eq!(rv["usage"]["output_tokens"], 6);

    let mut resp_stream_req = resp_req.clone();
    resp_stream_req["stream"] = json!(true);
    let (c, hdr, bs) = post_json(&st, "/v1/responses", &resp_stream_req, "").await;
    assert_eq!(c, 200);
    assert!(hdr.contains("text/event-stream"));
    assert!(bs.contains("event: response.created"));
    assert!(bs.contains("event: response.incomplete") || bs.contains("event: response.completed"));

    // 7. /anthropic/v1/messages + /count_tokens + cache_control + multimodal PNG VL
    let mut img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::new(2, 2);
    img.put_pixel(0, 0, Rgb([255, 0, 0]));
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png).unwrap();
    let png_b64 = B64.encode(&png_bytes);

    let anth_vl = json!({
        "system": [{"type": "text", "text": "Vision assistant", "cache_control": {"type": "ephemeral"}}],
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                {"type": "text", "text": "Describe"}
            ]
        }],
        "max_tokens": 4
    });
    let (c, _, bc) = post_json(&st, "/anthropic/v1/messages/count_tokens?beta=true", &anth_vl, "").await;
    assert_eq!(c, 200);
    let cnt_v: Value = serde_json::from_str(&bc).unwrap();
    assert!(cnt_v["input_tokens"].as_u64().unwrap() >= 184);

    let (c, _, bm) = post_json(&st, "/anthropic/v1/messages?beta=true", &anth_vl, "").await;
    assert_eq!(c, 200);
    let mv: Value = serde_json::from_str(&bm).unwrap();
    assert_eq!(mv["type"], "message");
    assert!(mv["usage"]["cache_creation_input_tokens"].is_u64());

    // 8. Long 25,000-token prompt (>12 mock prefill steps) completes without truncation
    let long_prompt = "a".repeat(25_000);
    let (c, _, bl) = post_json(&st, "/v1/completions", &json!({"prompt": long_prompt, "max_tokens": 4}), "").await;
    assert_eq!(c, 200);
    let lv: Value = serde_json::from_str(&bl).unwrap();
    assert_eq!(lv["usage"]["prompt_tokens"], 25_000);
    assert_eq!(lv["usage"]["completion_tokens"], 4);

    drv.shutdown();
}

#[tokio::test]
async fn test_live_sse_openai_and_anthropic_tools_empty_eos_stops_and_errors() {
    let tok = ModelTokenizer::builtin_fallback();
    let sample_text = concat!(
        "Reasoning step.</think>",
        "Calling tool now.\n\n",
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"lookup\">\n",
        "<｜DSML｜ parameter name=\"q\" string=\"true\">rust</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>"
    );
    // Encode raw text using real </think> and ｜DSML｜ special tokens (matching real 1214 output)
    let mut seq = Vec::new();
    let think_end_id = tok.special_token_id("</think>").unwrap();
    let dsml_id = tok.special_token_id("｜DSML｜").unwrap();
    let parts: Vec<&str> = sample_text.split("</think>").collect();
    seq.extend_from_slice(&tok.encode_literal(parts[0]));
    seq.push(think_end_id);
    for (i, dsml_part) in parts[1].split("｜DSML｜").enumerate() {
        if i > 0 {
            seq.push(dsml_id);
        }
        seq.extend_from_slice(&tok.encode_literal(dsml_part));
    }

    let backend = ScriptedBackend::new(seq, true);
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);

    let oai_req = json!({
        "messages": [{"role": "user", "content": "find rust"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "max_tokens": 512,
        "stream": false
    });
    let (c, _, body_ns) = post_json(&st, "/v1/chat/completions", &oai_req, "").await;
    assert_eq!(c, 200);
    let ns: Value = serde_json::from_str(&body_ns).unwrap();
    assert_eq!(ns["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(ns["choices"][0]["message"]["reasoning_content"], "Reasoning step.");
    assert_eq!(ns["choices"][0]["message"]["content"], "Calling tool now.");
    assert_eq!(ns["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
    assert_eq!(ns["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"q\":\"rust\",\"n\":3}");

    // Same request streaming OpenAI SSE matches non-streaming byte-for-byte + single role delta + [DONE]
    let mut oai_s = oai_req.clone();
    oai_s["stream"] = json!(true);
    let (c, _, body_s) = post_json(&st, "/v1/chat/completions", &oai_s, "").await;
    assert_eq!(c, 200);
    assert!(body_s.ends_with("data: [DONE]\n\n"));
    let mut role_cnt = 0;
    let mut s_reason = String::new();
    let mut s_content = String::new();
    let mut s_args = String::new();
    let mut s_fin = String::new();
    for line in body_s.lines() {
        if let Some(d) = line.strip_prefix("data: ") {
            if d == "[DONE]" { continue; }
            let v: Value = serde_json::from_str(d).unwrap();
            if let Some(ch) = v["choices"].as_array().and_then(|a| a.first()) {
                if ch["delta"]["role"].is_string() { role_cnt += 1; }
                if let Some(r) = ch["delta"]["reasoning_content"].as_str() { s_reason.push_str(r); }
                if let Some(t) = ch["delta"]["content"].as_str() { s_content.push_str(t); }
                if let Some(a) = ch["delta"]["tool_calls"][0]["function"]["arguments"].as_str() { s_args.push_str(a); }
                if let Some(f) = ch["finish_reason"].as_str() { s_fin = f.to_string(); }
            }
        }
    }
    assert_eq!(role_cnt, 1);
    assert_eq!(s_reason, "Reasoning step.");
    assert_eq!(s_content, "Calling tool now.");
    assert_eq!(s_args, "{\"q\":\"rust\",\"n\":3}");
    assert_eq!(s_fin, "tool_calls");

    // Anthropic live SSE matches non-streaming
    let anth_req = json!({
        "messages": [{"role": "user", "content": "find rust"}],
        "thinking": {"type": "enabled"},
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
        "max_tokens": 512,
        "stream": true
    });
    let (c, _, anth_s) = post_json(&st, "/v1/messages?beta=true", &anth_req, "").await;
    assert_eq!(c, 200);
    assert!(anth_s.contains("event: message_start"));
    assert!(anth_s.contains("thinking_delta"));
    assert!(anth_s.contains("text_delta"));
    assert!(anth_s.contains("input_json_delta"));
    assert!(anth_s.contains("\"stop_reason\":\"tool_use\""));
    assert!(anth_s.contains("event: message_stop"));

    // Busy vs faulted /health_generate & Anthropic 529 overloaded_error
    backend.inner.lock().unwrap().busy = true;
    let (c, _, _) = get_path(&st, "/health_generate", "").await;
    assert_eq!(c, 200); // busy != unhealthy!
    let (c, _, b529) = post_json(&st, "/v1/messages", &json!({"messages":[{"role":"user","content":"hi"}]}), "").await;
    assert_eq!(c, 529);
    assert!(b529.contains("overloaded_error"));
    backend.inner.lock().unwrap().busy = false;

    // Empty EOS emits single role delta + stop + [DONE] on OpenAI, and empty text block + end_turn on Anthropic
    {
        let mut g = backend.inner.lock().unwrap();
        g.planned_tokens.clear();
        g.end_with_eos = true;
    }
    let (c, _, empty_oai) = post_json(&st, "/v1/chat/completions", &json!({
        "messages": [{"role": "user", "content": "hi"}], "stream": true
    }), "").await;
    assert_eq!(c, 200);
    assert!(empty_oai.contains("\"role\":\"assistant\""));
    assert!(empty_oai.contains("\"finish_reason\":\"stop\""));
    assert!(empty_oai.ends_with("data: [DONE]\n\n"));

    let (c, _, empty_anth) = post_json(&st, "/v1/messages", &json!({
        "messages": [{"role": "user", "content": "hi"}], "stream": true
    }), "").await;
    assert_eq!(c, 200);
    assert!(empty_anth.contains("\"type\":\"text\""));
    assert!(empty_anth.contains("\"stop_reason\":\"end_turn\""));
    assert!(empty_anth.contains("event: message_stop"));

    // Mid-stream fatal engine error emits `event: error` WITHOUT `[DONE]` / `message_stop` and faults /health -> 503
    {
        let mut g = backend.inner.lock().unwrap();
        g.planned_tokens = tok.encode_literal("partial output before fault");
        g.steps = 0;
        g.step_error_after = Some(5);
    }
    let (c, _, err_sse) = post_json(&st, "/v1/chat/completions", &json!({
        "messages": [{"role": "user", "content": "hi"}], "stream": true
    }), "").await;
    assert_eq!(c, 200);
    assert!(err_sse.contains("event: error"));
    assert!(!err_sse.contains("[DONE]"));
    let (c, _, _) = get_path(&st, "/health", "").await;
    assert_eq!(c, 503);
    let (c, _, _) = get_path(&st, "/health_generate", "").await;
    assert_eq!(c, 503);

    drv.shutdown();
}

#[tokio::test]
async fn test_non_streaming_disconnect_reaps_slot_promptly() {
    let tok = ModelTokenizer::builtin_fallback();
    let backend = ScriptedBackend::new(tok.encode_literal("hello"), true);
    backend.inner.lock().unwrap().silent_steps = 10_000;
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), tok, false, false, None, None);

    let (mut client, mut server) = UnixStream::pair().unwrap();
    let st2 = Arc::clone(&st);
    let srv_task = tokio::spawn(async move {
        let req = read_http_request(&mut server, MAX_REQ_BYTES, READ_TIMEOUT).await.unwrap();
        handle_http_request(&st2, &req, &mut server).await;
    });
    let body = json!({"messages": [{"role": "user", "content": "wait"}], "max_tokens": 4}).to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:80\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client.write_all(raw.as_bytes()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(60)).await;
    drop(client); // client disconnects during silent prefill!

    tokio::time::timeout(Duration::from_secs(3), srv_task).await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(drv.snapshot_telemetry().engine.active_slots, 0);
    drv.shutdown();
}

#[tokio::test]
async fn test_unread_queue_overflow_cancels_only_stalled_request_and_driver_stays_healthy() {
    let eng = open_mock_engine(8, 65536, false, None, None);
    let drv = EngineDriver::spawn_with_tuning(eng, 0, 0);

    // 1. Submit a stalled request (> MAX_PENDING_BATCHES tokens) and NEVER read from its receiver
    let stalled_spec = SubmitSpec {
        max_tokens: (MAX_PENDING_BATCHES as i32) + 64,
        bypass_cache: true,
        ..Default::default()
    };
    let mut stalled_ack = drv.submit(stalled_spec, vec![0, 42, 43], Vec::new()).unwrap();

    // 2. Concurrently submit a healthy request and read all its tokens to completion
    let healthy_spec = SubmitSpec {
        max_tokens: 32,
        bypass_cache: true,
        ..Default::default()
    };
    let mut healthy_ack = drv.submit(healthy_spec, vec![0, 50, 51], Vec::new()).unwrap();
    let mut healthy_toks = 0usize;
    while let Some(res) = healthy_ack.rx.recv().await {
        let batch = res.expect("healthy request must not fail when sibling overflows");
        healthy_toks += batch.as_slice().len();
        if batch.as_slice().last().map(|e| e.finished != 0).unwrap_or(false) {
            break;
        }
    }
    assert_eq!(healthy_toks, 32);

    // 3. Give the driver a moment to overflow and cancel the stalled request
    tokio::time::sleep(Duration::from_millis(80)).await;
    // Drain the 256 buffered batches and confirm the channel closes WITHOUT a terminal finished event
    let mut saw_finished = false;
    let mut drained = 0usize;
    while let Some(res) = stalled_ack.rx.recv().await {
        if let Ok(b) = res {
            drained += 1;
            if b.as_slice().last().map(|e| e.finished != 0).unwrap_or(false) {
                saw_finished = true;
            }
        }
    }
    assert_eq!(drained, MAX_PENDING_BATCHES);
    assert!(!saw_finished, "overflowed channel must close before terminal event so caller sees Err");
    assert!(drv.is_healthy(), "driver must remain healthy after single-request overflow");
    assert_eq!(drv.snapshot_telemetry().engine.active_slots, 0);
    drv.shutdown();
}

#[tokio::test]
async fn test_failed_sse_timeout_and_write_deadline_abort_without_done() {
    // 1. Timeout error emits `event: error` with code="timeout" and NO `[DONE]`, reaps slot
    let tok = ModelTokenizer::builtin_fallback();
    let backend = ScriptedBackend::new(tok.encode_literal("never arrives"), true);
    backend.inner.lock().unwrap().silent_steps = 10_000;
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = Arc::new(ServerState {
        driver: Arc::clone(&drv),
        tokenizer: Arc::clone(&tok),
        vision_enabled: false,
        allow_remote_bind: false,
        api_key: None,
        cli_model_name: None,
        req_timeout: Duration::from_millis(120),
        stream_timeout: Duration::from_millis(120),
        completion_tail: (0, 1024),
        response_store: Arc::new(janght_serve::api::ResponseStore::new()),
        bitmask_cache: Arc::new(janght_serve::json_fsm::BitmaskLruCache::new()),
    });

    let (c, hdr, body) = post_json(&st, "/v1/chat/completions", &json!({
        "messages": [{"role": "user", "content": "slow"}], "stream": true, "max_tokens": 8
    }), "").await;
    assert_eq!(c, 200);
    assert!(hdr.contains("X-Accel-Buffering: no"));
    assert!(hdr.contains("Access-Control-Allow-Origin: *"));
    assert!(body.contains("event: error"));
    assert!(body.contains("\"code\":\"timeout\""));
    assert!(!body.contains("[DONE]"));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(drv.snapshot_telemetry().engine.active_slots, 0);
    assert!(drv.is_healthy());

    // 2. Stalled socket write hits write_all_deadline without hanging
    let (_peer_never_reads, mut writer) = UnixStream::pair().unwrap();
    let big = vec![b'X'; 4 * 1024 * 1024];
    let t0 = std::time::Instant::now();
    let err = write_all_deadline(&mut writer, &big, Duration::from_millis(80)).await.unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
    assert!(t0.elapsed() < Duration::from_secs(2));
    drv.shutdown();
}

#[tokio::test]
async fn test_driver_finishes_256_tokens_before_receiver_reads_exact_parity_8_seeds() {
    let direct_eng = open_mock_engine(8, 65536, false, None, None);
    let drv_eng = open_mock_engine(8, 65536, false, None, None);
    let drv = EngineDriver::spawn_with_tuning(drv_eng, 0, 0);

    for seed in 1u64..=8u64 {
        let prompt = vec![0, 40 + (seed as i32), 41, 42];
        // Direct engine reference
        let mut ref_spec = SubmitSpec {
            request_id: seed,
            seed,
            max_tokens: 256,
            bypass_cache: true,
            ..Default::default()
        };
        direct_eng.submit(&ref_spec, &prompt, &[]).unwrap();
        let mut ref_toks = Vec::new();
        let mut evbuf = [JanghtTokenEventC::default(); 64];
        while ref_toks.len() < 256 {
            let n = direct_eng.step(&mut evbuf).unwrap();
            for ev in &evbuf[..n] {
                if ev.request_id == seed {
                    ref_toks.push(ev.token_id);
                }
            }
        }
        ref_spec.request_id = 0;

        // Driver runs 256 tokens to completion BEFORE we read a single batch!
        let mut ack = drv.submit(ref_spec, prompt, Vec::new()).unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut drv_toks = Vec::new();
        while let Some(res) = ack.rx.recv().await {
            let batch = res.unwrap();
            for ev in batch.as_slice() {
                drv_toks.push(ev.token_id);
            }
            if batch.as_slice().last().map(|e| e.finished != 0).unwrap_or(false) {
                break;
            }
        }
        assert_eq!(drv_toks, ref_toks, "seed {seed} diverged");
    }
    drv.shutdown();
}

#[tokio::test]
async fn test_stop_sequence_mid_tool_and_multi_token_spec_batch_completion_tokens() {
    let tok = ModelTokenizer::builtin_fallback();
    let dsml_id = tok.special_token_id("｜DSML｜").unwrap();
    let think_end_id = tok.special_token_id("</think>").unwrap();

    // 1. Speculative 5-token batch where stop "STOP" completes on token #6 of 15 -> exact count = 6!
    let mut seq = Vec::new();
    seq.extend_from_slice(&tok.encode_literal("hiSTOPtrailing_never_counted"));
    let backend = ScriptedBackend::new(seq, true);
    backend.inner.lock().unwrap().tokens_per_step = 5;
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);

    let (c, _, b) = post_json(&st, "/v1/chat/completions", &json!({
        "messages": [{"role": "user", "content": "go"}],
        "thinking": {"type": "disabled"},
        "stop": ["STOP"],
        "max_tokens": 64
    }), "").await;
    assert_eq!(c, 200);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "hi");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["usage"]["completion_tokens"], 6); // 'h','i','S','T','O','P' = 6, NOT 10!

    // 2. Post-think stop sequence mid-tool reports stop_sequence on Anthropic (and stop on OpenAI)
    let mut mid_tool = Vec::new();
    mid_tool.extend_from_slice(&tok.encode_literal("STOP_in_think"));
    mid_tool.push(think_end_id);
    mid_tool.extend_from_slice(&tok.encode_literal("pro\n\n<"));
    mid_tool.push(dsml_id);
    mid_tool.extend_from_slice(&tok.encode_literal(" calls>\n<"));
    mid_tool.push(dsml_id);
    mid_tool.extend_from_slice(&tok.encode_literal(" invoke name=\"run\">\n<"));
    mid_tool.push(dsml_id);
    mid_tool.extend_from_slice(&tok.encode_literal(" parameter name=\"cmd\" string=\"true\">ls STOP_HERE</"));
    mid_tool.push(dsml_id);
    mid_tool.extend_from_slice(&tok.encode_literal(" parameter>\n</"));
    mid_tool.push(dsml_id);
    mid_tool.extend_from_slice(&tok.encode_literal(" invoke>\n</"));
    mid_tool.push(dsml_id);
    mid_tool.extend_from_slice(&tok.encode_literal(" calls>"));

    {
        let mut g = backend.inner.lock().unwrap();
        g.planned_tokens = mid_tool;
        g.tokens_per_step = 3;
    }
    let (c, _, ba) = post_json(&st, "/v1/messages", &json!({
        "messages": [{"role": "user", "content": "run"}],
        "thinking": {"type": "enabled"},
        "tools": [{"name": "run", "input_schema": {"type": "object"}}],
        "stop_sequences": ["STOP_HERE"],
        "max_tokens": 256
    }), "").await;
    assert_eq!(c, 200);
    let va: Value = serde_json::from_str(&ba).unwrap();
    assert_eq!(va["stop_reason"], "stop_sequence");
    assert_eq!(va["stop_sequence"], "STOP_HERE");
    // Ensure thinking text containing "STOP_in_think" was NOT stopped!
    assert_eq!(va["content"][0]["thinking"], "STOP_in_think");

    // 3. /v1/responses accurately counts output_tokens_details.reasoning_tokens
    let mut resp_seq = Vec::new();
    resp_seq.extend_from_slice(&tok.encode_literal("ten_chars!"));
    resp_seq.push(think_end_id);
    resp_seq.extend_from_slice(&tok.encode_literal("done"));
    {
        let mut g = backend.inner.lock().unwrap();
        g.planned_tokens = resp_seq;
        g.tokens_per_step = 1;
    }
    let (c, _, br) = post_json(&st, "/v1/responses", &json!({
        "input": "think then answer",
        "reasoning": {"effort": "high"},
        "max_output_tokens": 64
    }), "").await;
    assert_eq!(c, 200);
    let vr: Value = serde_json::from_str(&br).unwrap();
    assert_eq!(vr["usage"]["output_tokens_details"]["reasoning_tokens"], 10);

    // 4. Anthropic /count_tokens thinking delta & bad role 400
    let (c, _, b_off) = post_json(&st, "/v1/messages/count_tokens", &json!({
        "messages": [{"role": "user", "content": "hello"}],
        "thinking": {"type": "disabled"}
    }), "").await;
    assert_eq!(c, 200);
    let (c, _, b_on) = post_json(&st, "/v1/messages/count_tokens", &json!({
        "messages": [{"role": "user", "content": "hello"}],
        "thinking": {"type": "enabled"}
    }), "").await;
    assert_eq!(c, 200);
    let t_off = serde_json::from_str::<Value>(&b_off).unwrap()["input_tokens"].as_u64().unwrap();
    let t_on = serde_json::from_str::<Value>(&b_on).unwrap()["input_tokens"].as_u64().unwrap();
    assert!(t_on > t_off, "thinking enabled should add reasoning effort tokens");

    let (c, _, _) = post_json(&st, "/v1/messages/count_tokens", &json!({
        "messages": [{"role": "alien", "content": "hello"}]
    }), "").await;
    assert_eq!(c, 400);

    // 5. Vision OFF rejects images 400 BEFORE base64 decoding (even with garbage base64)
    let (c, _, _) = post_json(&st, "/v1/chat/completions", &json!({
        "messages": [{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!NOT_BASE64!!!"}}]
        }]
    }), "").await;
    assert_eq!(c, 400);
    let (c, _, _) = post_json(&st, "/v1/messages", &json!({
        "messages": [{
            "role": "user",
            "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "!!!BAD!!!"}}]
        }]
    }), "").await;
    assert_eq!(c, 400);

    // 6. Vision ON rejects images in system/assistant roles with 400
    let st_vl = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), true, false, None, None);
    let (c, _, _) = post_json(&st_vl, "/v1/chat/completions", &json!({
        "messages": [
            {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
            {"role": "user", "content": "hi"}
        ]
    }), "").await;
    assert_eq!(c, 400);
    let (c, _, _) = post_json(&st_vl, "/v1/messages", &json!({
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}
        ]
    }), "").await;
    assert_eq!(c, 400);

    drv.shutdown();
}

#[test]
fn test_request_ids_are_not_reused_after_a_restart() {
    let first_id = || {
        let drv = EngineDriver::spawn_with_tuning(open_mock_engine(1, 4096, false, None, None), 0, 0);
        let id = drv.alloc_request_id();
        assert_eq!(drv.alloc_request_id(), id + 1);
        drv.shutdown();
        id
    };
    let before = first_id();
    std::thread::sleep(Duration::from_millis(1100));
    let after = first_id();
    assert!(after > before + 100_000, "call ids of an old chat come back: {before} then {after}");
    assert!(after < 1 << 53, "must stay exact in JavaScript numbers");
}

#[tokio::test]
async fn test_responses_marks_a_cut_off_call_or_message_incomplete() {
    let tok = ModelTokenizer::builtin_fallback();
    let encode = |text: &str| {
        let mut ids = Vec::new();
        for (i, part) in text.split("｜DSML｜").enumerate() {
            if i > 0 {
                ids.push(tok.special_token_id("｜DSML｜").unwrap());
            }
            ids.extend_from_slice(&tok.encode_literal(part));
        }
        ids
    };
    let call = |path: &str| format!("<｜DSML｜ invoke name=\"rm\"><｜DSML｜ parameter name=\"path\" string=\"true\">{path}");
    let end = "</｜DSML｜ parameter></｜DSML｜ invoke>";
    // The token limit lands inside the second call's path.
    let cut_call = encode(&format!("<｜DSML｜ calls>{}{end}{}", call("/tmp/a"), call("/tmp")));
    let backend = ScriptedBackend::new(cut_call, false);
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);
    let run = |stream: bool| {
        let st = Arc::clone(&st);
        async move {
            let req = json!({
                "input": "clean up", "reasoning": {"effort": "none"}, "stream": stream,
                "tools": [{"type": "function", "name": "rm", "parameters": {"type": "object"}}]
            });
            post_json(&st, "/v1/responses", &req, "").await.2
        }
    };
    let items_done = |sse: &str| -> Vec<Value> {
        sse.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|d| serde_json::from_str::<Value>(d).unwrap())
            .filter(|v| v["type"] == "response.output_item.done")
            .map(|v| v["item"].clone())
            .collect()
    };
    let last = |sse: &str| -> Value {
        serde_json::from_str(sse.lines().rev().find_map(|l| l.strip_prefix("data: ")).unwrap()).unwrap()
    };

    let sse = run(true).await;
    let items = items_done(&sse);
    assert_eq!(items.len(), 2);
    assert_eq!((&items[0]["status"], &items[0]["arguments"]), (&json!("completed"), &json!("{\"path\":\"/tmp/a\"}")));
    assert_eq!((&items[1]["status"], &items[1]["arguments"]), (&json!("incomplete"), &json!("{\"path\":\"/tmp")));
    let fin = last(&sse);
    assert_eq!(fin["type"], "response.incomplete");
    assert_eq!(fin["response"]["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(fin["response"]["output"], json!(items));

    // Plain text cut by the limit, streamed and not. A finished reply stays completed.
    for (eos, status) in [(false, "incomplete"), (true, "completed")] {
        {
            let mut g = backend.inner.lock().unwrap();
            g.planned_tokens = tok.encode_literal("half a sent");
            g.end_with_eos = eos;
        }
        let whole: Value = serde_json::from_str(&run(false).await).unwrap();
        let streamed = last(&run(true).await)["response"].clone();
        for r in [whole, streamed] {
            assert_eq!(r["status"], status);
            assert_eq!(r["output"][0]["status"], status, "{r}");
            assert_eq!(r["incomplete_details"].is_null(), eos, "{r}");
        }
    }
    drv.shutdown();
}

#[tokio::test]
async fn test_endless_headers_are_read_in_linear_time() {
    let (mut c, mut s) = UnixStream::pair().unwrap();
    let writer = tokio::spawn(async move {
        let _ = c.write_all(b"GET / HTTP/1.1\r\nX: ").await;
        let _ = c.write_all(&vec![b'a'; 5 * 1024 * 1024]).await;
    });
    // Rescanning everything on each read does not finish in time.
    let err = read_http_request(&mut s, 4 * 1024 * 1024, Duration::from_secs(5)).await.unwrap_err();
    assert_eq!(err, HttpReadError::PayloadTooLarge);
    drop(s);
    writer.await.unwrap();

    // The end marker is found wherever the reads split it.
    for cut in 1..=4 {
        let (mut c, mut s) = UnixStream::pair().unwrap();
        let reader = tokio::spawn(async move { read_http_request(&mut s, 1024, READ_TIMEOUT).await });
        let raw = b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let (a, b) = raw.split_at(raw.len() - cut);
        c.write_all(a).await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        c.write_all(b).await.unwrap();
        assert_eq!(reader.await.unwrap().unwrap().path, "/health");
    }
}

#[tokio::test]
async fn test_too_large_upload_is_told_so_instead_of_a_reset() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    // Like most HTTP clients: send the whole body, then look for the answer.
    let client = std::thread::spawn(move || {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(addr)?;
        c.write_all(b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 16777216\r\n\r\n")?;
        c.write_all(&vec![b'x'; 16 * 1024 * 1024])?;
        let mut resp = String::new();
        c.read_to_string(&mut resp)?;
        std::io::Result::Ok(resp)
    });
    {
        let (mut server, _) = listener.accept().await.unwrap();
        let err = read_http_request(&mut server, 1024 * 1024, READ_TIMEOUT).await.unwrap_err();
        assert_eq!(err, HttpReadError::PayloadTooLarge);
        answer_read_error(&mut server, err).await;
    }
    let resp = client.join().unwrap().expect("the client lost the answer");
    assert!(resp.starts_with("HTTP/1.1 413 ") && resp.ends_with("request payload too large\"}"), "{resp}");
}

// The engine frees a cancelled slot without a last row: the driver must go idle, not step an empty engine.
#[tokio::test]
async fn test_driver_goes_idle_after_cancel_without_a_final_event() {
    let backend = ScriptedBackend::new(vec![5; 64], false);
    backend.inner.lock().unwrap().silent_steps = 4;
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let ack = drv.submit(SubmitSpec { max_tokens: 64, ..Default::default() }, vec![0, 42], Vec::new()).unwrap();
    drv.cancel(ack.request_id);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let before = backend.inner.lock().unwrap().steps;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let after = backend.inner.lock().unwrap().steps;
    assert_eq!(before, after, "driver kept stepping an idle engine");
    assert!(drv.is_healthy());
    drv.shutdown();
}

/// An engine whose submit does not return until the test lets it.
struct StuckBackend {
    inner: Arc<ScriptedBackend>,
    gate: (Mutex<bool>, std::sync::Condvar),
}

impl EngineBackend for StuckBackend {
    fn caps(&self) -> JanghtCapsC {
        self.inner.caps
    }
    fn submit(&self, spec: &SubmitSpec, prompt: &[i32], imgs: &[JanghtImageC]) -> Result<u32, i32> {
        let mut open = self.gate.0.lock().unwrap();
        while !*open {
            open = self.gate.1.wait(open).unwrap();
        }
        self.inner.submit(spec, prompt, imgs)
    }
    fn prompt_logprobs(&self, prompt: &[i32]) -> Result<(Vec<f32>, i32, f32), i32> {
        self.inner.prompt_logprobs(prompt)
    }
    fn cancel(&self, request_id: u64) -> Result<(), i32> {
        self.inner.cancel(request_id)
    }
    fn abort_all(&self) -> Result<(), i32> {
        self.inner.abort_all()
    }
    fn step(&self, buf: &mut [JanghtTokenEventC]) -> Result<usize, i32> {
        self.inner.step(buf)
    }
    fn read_telemetry(&self) -> Result<JanghtTelemetryC, i32> {
        self.inner.read_telemetry()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_requests_waiting_for_the_engine_do_not_hold_up_other_connections() {
    let tok = ModelTokenizer::builtin_fallback();
    let backend = Arc::new(StuckBackend {
        inner: ScriptedBackend::new(tok.encode_literal("ok"), true),
        gate: (Mutex::new(false), std::sync::Condvar::new()),
    });
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&backend), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), tok, false, false, None, None);

    // One request for each of the server's two threads, plus one. The engine takes them after 3 s.
    let gate = Arc::clone(&backend);
    let opener = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(3));
        *gate.gate.0.lock().unwrap() = true;
        gate.gate.1.notify_all();
    });
    let waiting: Vec<_> = (0..3)
        .map(|_| {
            let st = Arc::clone(&st);
            tokio::spawn(async move { post_json(&st, "/v1/completions", &json!({"prompt": "hi"}), "").await.0 })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(200));
    let t0 = std::time::Instant::now();
    assert_eq!(get_path(&st, "/health", "").await.0, 200);
    assert!(t0.elapsed() < Duration::from_secs(1), "/health waited {:?} for the other requests", t0.elapsed());
    for w in waiting {
        assert_eq!(w.await.unwrap(), 200);
    }
    opener.join().unwrap();
    drv.shutdown();
}

#[tokio::test]
async fn test_head_probes_and_echo_logprobs_max_tokens_zero() {
    let tok = ModelTokenizer::builtin_fallback();
    let eng = open_mock_engine(4, 4096, false, None, None);
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&eng), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), tok, false, false, None, None);

    // 1. RFC 9110 HEAD probes return 200 headers with 0-byte body
    for path in ["/health", "/metrics", "/v1/models"] {
        let raw_req = format!("HEAD {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        let (code, _hdrs, body) = dispatch_raw(&st, raw_req.as_bytes()).await;
        assert_eq!(code, 200, "HEAD {path} failed");
        assert!(body.is_empty(), "HEAD {path} must have empty body, got {body:?}");
    }

    // 2. /v1/completions echo:true + logprobs:1 + max_tokens:0 returns complete schema & 0 completion tokens
    let (code, _hdrs, body) = post_json(
        &st,
        "/v1/completions",
        &json!({
            "prompt": "hello world",
            "echo": true,
            "logprobs": 1,
            "max_tokens": 0
        }),
        "",
    )
    .await;
    assert_eq!(code, 200, "echo+logprobs+max_tokens:0 failed: {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["usage"]["completion_tokens"], 0);
    let ptoks = v["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    assert_eq!(v["usage"]["total_tokens"].as_u64().unwrap() as usize, ptoks);
    assert_eq!(v["choices"][0]["text"], "hello world");
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"].as_array().unwrap().len(), ptoks);
    assert_eq!(lp["token_logprobs"].as_array().unwrap().len(), ptoks);
    assert_eq!(lp["text_offset"].as_array().unwrap().len(), ptoks);

    // 3. max_tokens:0 without echo+logprobs still returns 400
    let (bad_code, _, _) = post_json(
        &st,
        "/v1/completions",
        &json!({ "prompt": "hello", "max_tokens": 0 }),
        "",
    )
    .await;
    assert_eq!(bad_code, 400);

    drv.shutdown();
}

#[tokio::test]
async fn test_text_offset_points_into_the_echoed_text() {
    let tok = ModelTokenizer::builtin_fallback(); // one token per byte
    let eng = open_mock_engine(4, 4096, false, None, None);
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&eng), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);
    let text = "é日 ok";
    let chars = [0usize, 0, 1, 1, 1, 2, 3, 4];
    for (prompt, bos, offsets) in [
        (json!(text), false, chars.to_vec()),
        (json!(text), true, [&[0usize][..], &chars[..]].concat()),
        (json!(tok.encode_literal(text)), false, chars.to_vec()),
    ] {
        for max_tokens in [0, 1] {
            let req = json!({
                "prompt": prompt, "add_special_tokens": bos, "echo": true, "logprobs": 1, "max_tokens": max_tokens
            });
            let (code, _, body) = post_json(&st, "/v1/completions", &req, "").await;
            assert_eq!(code, 200, "{body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            let choice = &v["choices"][0];
            assert!(choice["text"].as_str().unwrap().starts_with(text));
            let mut want = offsets.clone();
            if max_tokens == 1 {
                want.push(text.chars().count());
            }
            assert_eq!(choice["logprobs"]["text_offset"], json!(want), "bos={bos} max_tokens={max_tokens}");
        }
    }
    drv.shutdown();
}

#[tokio::test]
async fn test_completions_echo_and_stream_are_honoured_with_and_without_logprobs() {
    let tok = ModelTokenizer::builtin_fallback();
    let eng = open_mock_engine(4, 4096, false, None, None);
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&eng), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), Arc::clone(&tok), false, false, None, None);
    let run = |extra: Value, stream: bool| {
        let st = Arc::clone(&st);
        async move {
            let mut req = json!({"prompt": "Once upon", "max_tokens": 5, "temperature": 0, "stream": stream});
            req.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let (code, hdrs, body) = post_json(&st, "/v1/completions", &req, "").await;
            assert_eq!(code, 200, "{body}");
            if !stream {
                let v: Value = serde_json::from_str(&body).unwrap();
                return (v["choices"][0].clone(), v["usage"].clone());
            }
            assert!(hdrs.contains("text/event-stream"), "{extra}: {hdrs}");
            assert!(body.ends_with("data: [DONE]\n\n"));
            let frames = body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]");
            let (mut choice, mut usage, mut text) = (Value::Null, Value::Null, String::new());
            for v in frames.map(|d| serde_json::from_str::<Value>(d).unwrap()) {
                if let Some(c) = v["choices"].get(0) {
                    text.push_str(c["text"].as_str().unwrap());
                    choice = c.clone();
                } else {
                    usage = v["usage"].clone();
                }
            }
            choice["text"] = json!(text);
            (choice, usage)
        }
    };
    let plain = run(json!({}), false).await.0["text"].as_str().unwrap().to_string();
    for stream in [false, true] {
        let echoed = run(json!({"echo": true}), stream).await.0;
        assert_eq!(echoed["text"], format!("Once upon{plain}"), "stream={stream}");
        assert_eq!(run(json!({}), stream).await.0["text"], plain);
    }
    for max_tokens in [0, 1] {
        let req = json!({"echo": true, "logprobs": 1, "max_tokens": max_tokens});
        assert_eq!(run(req.clone(), true).await, run(req, false).await);
    }
    drv.shutdown();
}

#[tokio::test]
async fn test_head_of_a_single_model_matches_get() {
    let tok = ModelTokenizer::builtin_fallback();
    let eng = open_mock_engine(4, 4096, false, None, None);
    let drv = EngineDriver::spawn_with_tuning(Arc::clone(&eng), 0, 0);
    let st = ServerState::new(Arc::clone(&drv), tok, false, false, None, None);
    for (id, status) in [(st.openai_model_name(), 200), ("nope".to_string(), 404)] {
        let path = format!("/v1/models/{id}");
        let get = get_path(&st, &path, "").await;
        let raw = format!("HEAD {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        let head = dispatch_raw(&st, raw.as_bytes()).await;
        assert_eq!((head.0, get.0), (status, status), "{path}");
        assert_eq!(head.1, get.1, "same headers");
        assert_eq!(head.2, "");
    }
    drv.shutdown();
}
