//! OpenAI-compatible endpoints:
//! - `POST /v1/chat/completions` (JSON + live SSE, tools, thinking, VL, prefix cache)
//! - `POST /v1/completions` (JSON + live SSE + prompt_logprobs / echo NLL)
//! - `POST /tokenize`

use crate::api::{
    collect_generation, map_openai_submit_error, unix_timestamp_secs, GenError, ServerState,
    SsePacer,
};
use crate::driver::compute_wait_step_cap;
use crate::dsml::{
    parse_with_parser, PostThinkStopFilter, StreamEvent, StreamingDsmlParser,
};
use crate::ffi::{
    SubmitSpec, JANGHT_ERR_BUSY, JANGHT_ERR_MEMORY_FLOOR, JANGHT_ERR_MISSING,
    JANGHT_STOP_CANCELLED, JANGHT_STOP_EOS,
};
use crate::http::{
    write_json_response, write_simple_error, ParsedHttpRequest,
    PeerDisconnectCheck, PEER_CHECK_INTERVAL,
};
use crate::json_fsm::{parse_response_format, ConstrainedMasker};
use crate::params::{
    auto_shared_prefix_breakpoint, clamp_max_tokens_to_context, completion_breakpoint_for,
    default_openai_max_tokens, parse_bool_field, parse_cache_controls, parse_chat_conversation,
    parse_explicit_max_tokens, parse_json_strict, parse_openai_stops, parse_render_opts,
    parse_sampling, parse_tool_choice, parse_tools, resolve_openai_thinking, ApiParamError,
};
use crate::template::encode_messages_1214_with_opts;
use crate::tokenizer::StreamingUtf8Decoder;
use crate::vision::{prepare_request_images, VisionError};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncRead, AsyncWrite};

fn openai_finish_reason(
    matched_stop: bool,
    truncated_tool_call: bool,
    completed_tool_calls: usize,
    finish_reason_code: u8,
) -> &'static str {
    if matched_stop {
        "stop"
    } else if truncated_tool_call {
        "length"
    } else if completed_tool_calls > 0 {
        "tool_calls"
    } else if finish_reason_code == JANGHT_STOP_EOS {
        "stop"
    } else {
        "length"
    }
}

fn check_choice_count(body: &Value) -> Result<(), ApiParamError> {
    if body.get("n").is_some_and(|n| !n.is_null() && n.as_f64() != Some(1.0)) {
        return Err(ApiParamError::invalid_param("n", "Only n=1 is supported"));
    }
    Ok(())
}

pub async fn handle_chat_completions<S: AsyncRead + AsyncWrite + Unpin + PeerDisconnectCheck>(
    state: &Arc<ServerState>,
    req: &ParsedHttpRequest,
    stream: &mut S,
) {
    let val = match parse_json_strict(&req.body) {
        Ok(v) => v,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };
    let Some(root) = val.as_object() else {
        let _ = write_simple_error(stream, 400, "request body must be a JSON object").await;
        return;
    };

    if let Err(e) = check_choice_count(&val) {
        let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
        return;
    }
    let want_stream = match parse_bool_field(root, "stream", false) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let include_usage = root
        .get("stream_options")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let sampling = match parse_sampling(root) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let (thinking_enabled, reasoning_effort) = match resolve_openai_thinking(root) {
        Ok(t) => t,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let cache_ctrl = match parse_cache_controls(root) {
        Ok(c) => c,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let stops = match parse_openai_stops(root) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let explicit_max = match parse_explicit_max_tokens(
        root,
        &["max_tokens", "max_completion_tokens", "max_output_tokens"],
    ) {
        Ok(m) => m,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };

    let tools = match parse_tools(root) {
        Ok(t) => t,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };
    let tool_choice = match parse_tool_choice(root) {
        Ok(tc) => tc,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };
    let conv = match parse_chat_conversation(root, state.vision_enabled, true) {
        Ok(c) => c,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };
    let compiled_schema = match parse_response_format(root) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };

    let mut prepared_images = if conv.images.is_empty() {
        Vec::new()
    } else {
        match prepare_request_images(&conv.images) {
            Ok(imgs) => imgs,
            Err(VisionError::BadRequest(msg)) => {
                let _ = write_simple_error(stream, 400, &msg).await;
                return;
            }
            Err(VisionError::Overloaded(msg)) => {
                let _ = write_simple_error(stream, 503, &msg).await;
                return;
            }
        }
    };

    let encoded = match encode_messages_1214_with_opts(
        &conv.messages,
        &tools,
        &tool_choice,
        thinking_enabled,
        reasoning_effort,
        conv.openai_trailing_prefill,
        parse_render_opts(root),
    ) {
        Ok(e) => e,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };

    let prompt_ids = if prepared_images.is_empty() {
        match state.tokenizer.encode_prompt(&encoded.prompt) {
            Ok(ids) => ids,
            Err(e) => {
                let _ = write_simple_error(stream, 400, &e).await;
                return;
            }
        }
    } else {
        match state
            .tokenizer
            .encode_prompt_vl(&encoded.prompt, &mut prepared_images)
        {
            Ok(ids) => ids,
            Err(e) => {
                let _ = write_simple_error(stream, 400, &e).await;
                return;
            }
        }
    };

    let prompt_len = prompt_ids.len();
    let requested_max = explicit_max.unwrap_or_else(|| default_openai_max_tokens(reasoning_effort));
    let max_tokens = match clamp_max_tokens_to_context(requested_max, prompt_len, state.max_model_len()) {
        Ok(m) => m,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };

    let cache_breakpoint = if cache_ctrl.cache_breakpoint > 0 {
        cache_ctrl.cache_breakpoint
    } else {
        auto_shared_prefix_breakpoint(
            &prompt_ids,
            &state.tokenizer,
            !prepared_images.is_empty(),
            cache_ctrl.bypass_cache,
        )
    };

    let spec = SubmitSpec {
        request_id: 0,
        seed: sampling.seed,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        min_p: sampling.min_p,
        repetition_penalty: sampling.repetition_penalty,
        presence_penalty: sampling.presence_penalty,
        frequency_penalty: sampling.frequency_penalty,
        max_tokens,
        reasoning_effort,
        thinking_enabled,
        cache_salt_hash: cache_ctrl.cache_salt_hash,
        ignore_eos: cache_ctrl.ignore_eos,
        bypass_cache: cache_ctrl.bypass_cache,
        cache_breakpoint,
    };

    let masker = compiled_schema.map(|schema| {
        Box::new(
            ConstrainedMasker::new(
                schema,
                Arc::clone(&state.tokenizer),
                Arc::clone(&state.bitmask_cache),
                encoded.output_starts_in_thinking,
            )
            .with_tools(encoded.tools_active),
        )
    });
    let ack = match state
        .driver
        .submit_checked(spec, prompt_ids, prepared_images, masker, stream.queued_peer_check())
    {
        Ok(a) => a,
        Err(_) if stream.is_peer_closed() => return,
        Err(rc) => {
            let (st, msg) = map_openai_submit_error(rc);
            let _ = write_simple_error(stream, st, &msg).await;
            return;
        }
    };

    let req_id = ack.request_id;
    let cached_tokens = ack.cached_tokens;
    let created = unix_timestamp_secs();
    let model = state.openai_model_name();
    let cmpl_id = format!("chatcmpl-ds41-{req_id}");

    let mut parser = StreamingDsmlParser::for_prompt(&encoded, tool_choice);
    if root.get("parallel_tool_calls") == Some(&Value::Bool(false)) {
        parser.limit_to_one(want_stream);
    }
    if !want_stream {
        match collect_generation(
            state,
            stream,
            ack,
            prompt_len,
            max_tokens,
            stops,
            encoded.output_starts_in_thinking,
            state.req_timeout,
        )
        .await
        {
            Ok(gen) => {
                let mut parsed = parse_with_parser(&gen.raw_text, parser);
                if gen.matched_stop.is_none() {
                    parsed.show_unfinished_call();
                }
                let finish_reason = openai_finish_reason(
                    gen.matched_stop.is_some(),
                    parsed.truncated_tool_call,
                    parsed.tool_calls.len(),
                    gen.finish_reason_code,
                );
                let mut msg_obj = serde_json::Map::new();
                msg_obj.insert("role".to_string(), json!("assistant"));
                msg_obj.insert("content".to_string(), json!(parsed.content));
                msg_obj.insert("reasoning_content".to_string(), json!(parsed.reasoning));
                if !parsed.tool_calls.is_empty() {
                    let tcs: Vec<Value> = parsed
                        .tool_calls
                        .iter()
                        .enumerate()
                        .map(|(i, tc)| {
                            json!({
                                "id": format!("call_{req_id}_{i}"),
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments_json,
                                }
                            })
                        })
                        .collect();
                    msg_obj.insert("tool_calls".to_string(), Value::Array(tcs));
                }
                let resp = json!({
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": Value::Object(msg_obj),
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": gen.completion_tokens,
                        "total_tokens": prompt_len + gen.completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": cached_tokens },
                    }
                });
                let _ = write_json_response(stream, 200, &resp.to_string()).await;
            }
            Err(GenError::Disconnected) => {}
            Err(err) => {
                let status = if matches!(err, GenError::Timeout) { 504 } else { 500 };
                let _ = write_simple_error(stream, status, &err.message()).await;
            }
        }
        return;
    }

    // Live SSE streaming
    if req.write_sse_headers(stream).await.is_err() {
        state.driver.cancel(req_id);
        return;
    }

    let mut ack = ack;
    let deadline = Instant::now() + state.stream_timeout;
    let wait_step_cap = compute_wait_step_cap(prompt_len, max_tokens);
    let eos_id = state.tokenizer.eos_token_id();
    let has_stops = stops.iter().any(|s| !s.is_empty());
    let mut stop_filter = PostThinkStopFilter::new(stops, encoded.output_starts_in_thinking);
    let mut decoder = StreamingUtf8Decoder::new();

    let mut role_sent = false;
    let mut completion_tokens = 0usize;
    let mut finish_reason_code: u8 = 0;
    let mut steps_seen = 0usize;
    let mut finished = false;
    let mut stream_err: Option<GenError> = None;
    let mut events_buf: Vec<StreamEvent> = Vec::new();
    let mut token_delta = String::new();

    let mut sse_pacer = SsePacer::from_env();
    macro_rules! flush_events {
        () => {{
            for ev in events_buf.drain(..) {
                let chunk_opt = match ev {
                    StreamEvent::ReasoningDelta(d) if !d.is_empty() => {
                        let mut delta = serde_json::Map::new();
                        if !role_sent {
                            delta.insert("role".to_string(), json!("assistant"));
                            role_sent = true;
                        }
                        delta.insert("reasoning_content".to_string(), json!(d));
                        Some(json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": Value::Null}],
                        }))
                    }
                    StreamEvent::TextDelta(d) if !d.is_empty() => {
                        let mut delta = serde_json::Map::new();
                        if !role_sent {
                            delta.insert("role".to_string(), json!("assistant"));
                            role_sent = true;
                        }
                        delta.insert("content".to_string(), json!(d));
                        Some(json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": Value::Null}],
                        }))
                    }
                    StreamEvent::ToolStart { index, name } => {
                        let mut delta = serde_json::Map::new();
                        if !role_sent {
                            delta.insert("role".to_string(), json!("assistant"));
                            role_sent = true;
                        }
                        delta.insert(
                            "tool_calls".to_string(),
                            json!([{
                                "index": index,
                                "id": format!("call_{req_id}_{index}"),
                                "type": "function",
                                "function": { "name": name, "arguments": "" }
                            }]),
                        );
                        Some(json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": Value::Null}],
                        }))
                    }
                    StreamEvent::ToolArgsDelta { index, json_delta } if !json_delta.is_empty() => {
                        Some(json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": index,
                                        "function": { "arguments": json_delta }
                                    }]
                                },
                                "finish_reason": Value::Null
                            }],
                        }))
                    }
                    _ => None,
                };
                if let Some(chunk) = chunk_opt {
                    sse_pacer.pace_before_delta(state.driver.active_prefills()).await;
                    let frame = format!("data: {chunk}\n\n");
                    if req.write_sse_frame(stream, frame.as_bytes(), false).await.is_err() {
                        state.driver.cancel(req_id);
                        return;
                    }
                }
            }
        }};
    }

    while !finished {
        let now = Instant::now();
        if now >= deadline {
            state.driver.cancel(req_id);
            stream_err = Some(GenError::Timeout);
            break;
        }
        let wait_for = (deadline - now).min(PEER_CHECK_INTERVAL);
        match tokio::time::timeout(wait_for, ack.rx.recv()).await {
            Err(_) => {
                if stream.is_peer_closed() {
                    state.driver.cancel(req_id);
                    return;
                }
                continue;
            }
            Ok(None) => {
                state.driver.cancel(req_id);
                stream_err = Some(GenError::Engine(-6));
                break;
            }
            Ok(Some(Err(rc))) => {
                stream_err = Some(GenError::Engine(rc));
                break;
            }
            Ok(Some(Ok(batch))) => {
                steps_seen += 1;
                if steps_seen > wait_step_cap {
                    state.driver.cancel(req_id);
                    stream_err = Some(GenError::Timeout);
                    break;
                }
                for ev in batch.as_slice() {
                    if ev.stop_reason == JANGHT_STOP_CANCELLED {
                        finish_reason_code = JANGHT_STOP_CANCELLED;
                        finished = true;
                        break;
                    }
                    let is_eos = ev.stop_reason == JANGHT_STOP_EOS || ev.token_id == eos_id;
                    completion_tokens += 1;
                    if !is_eos {
                        token_delta.clear();
                        decoder.push_token(
                            &state.tokenizer,
                            ev.token_id,
                            ev.finished != 0,
                            &mut token_delta,
                        );
                        if !token_delta.is_empty() {
                            if has_stops {
                                let piece = stop_filter.push(&token_delta);
                                if !piece.is_empty() {
                                    parser.push(&piece, &mut events_buf);
                                }
                                if stop_filter.matched_stop().is_some() {
                                    state.driver.cancel(req_id);
                                    finish_reason_code = JANGHT_STOP_EOS;
                                    finished = true;
                                    break;
                                }
                            } else {
                                parser.push(&token_delta, &mut events_buf);
                            }
                        }
                    }
                    if ev.finished != 0 {
                        finish_reason_code = ev.stop_reason;
                        finished = true;
                        break;
                    }
                }
                flush_events!();
            }
        }
    }

    if let Some(err) = stream_err {
        let payload = json!({
            "error": {
                "type": "server_error",
                "code": err.sse_code(),
                "message": err.message(),
            }
        });
        let frame = format!("event: error\ndata: {payload}\n\n");
        let _ = req.write_sse_frame(stream, frame.as_bytes(), true).await;
        return;
    }

    token_delta.clear();
    decoder.finish(&mut token_delta);
    if has_stops {
        if stop_filter.matched_stop().is_none() {
            if !token_delta.is_empty() {
                let p = stop_filter.push(&token_delta);
                if !p.is_empty() {
                    parser.push(&p, &mut events_buf);
                }
            }
            let tail = stop_filter.finish();
            if !tail.is_empty() {
                parser.push(&tail, &mut events_buf);
            }
        }
    } else if !token_delta.is_empty() {
        parser.push(&token_delta, &mut events_buf);
    }
    parser.finish(&mut events_buf);
    flush_events!();

    // If EOS arrived with zero emitted content/reasoning/tool deltas, emit role once
    if !role_sent {
        let role_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": Value::Null}],
        });
        let frame = format!("data: {role_chunk}\n\n");
        if req.write_sse_frame(stream, frame.as_bytes(), false).await.is_err() {
            return;
        }
    }

    let finish_reason = openai_finish_reason(
        stop_filter.matched_stop().is_some(),
        parser.truncated_tool_call(),
        parser.completed_tool_calls(),
        finish_reason_code,
    );
    let fin_chunk = json!({
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    });
    if req.write_sse_frame(stream, format!("data: {fin_chunk}\n\n").as_bytes(), false)
        .await
        .is_err()
    {
        return;
    }

    if include_usage {
        let usage_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens },
            }
        });
        if req.write_sse_frame(stream, format!("data: {usage_chunk}\n\n").as_bytes(), false)
            .await
            .is_err()
        {
            return;
        }
    }

    let _ = req.write_sse_frame(stream, b"data: [DONE]\n\n", true).await;
}

pub async fn handle_tokenize<S: AsyncRead + AsyncWrite + Unpin>(
    state: &Arc<ServerState>,
    body: &[u8],
    stream: &mut S,
) {
    let val = match parse_json_strict(body) {
        Ok(v) => v,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };
    let Some(root) = val.as_object() else {
        let _ = write_simple_error(stream, 400, "request body must be a JSON object").await;
        return;
    };
    let Some(prompt) = root.get("prompt").and_then(|v| v.as_str()) else {
        let _ = write_simple_error(stream, 400, "missing required string field 'prompt'").await;
        return;
    };
    let add_special = match parse_bool_field(root, "add_special_tokens", true) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };

    let mut tokens = Vec::new();
    if add_special {
        tokens.push(state.tokenizer.bos_token_id());
    }
    tokens.extend_from_slice(&state.tokenizer.encode_literal(prompt));

    use std::fmt::Write as _;
    let mut out = String::with_capacity(tokens.len() * 7 + 64);
    out.push_str("{\"tokens\":[");
    for (i, &t) in tokens.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{t}");
    }
    let _ = write!(
        out,
        "],\"count\":{},\"max_model_len\":{}}}",
        tokens.len(),
        state.max_model_len()
    );
    let _ = write_json_response(stream, 200, &out).await;
}

pub async fn handle_completions<S: AsyncRead + AsyncWrite + Unpin + PeerDisconnectCheck>(
    state: &Arc<ServerState>,
    req: &ParsedHttpRequest,
    stream: &mut S,
) {
    let val = match parse_json_strict(&req.body) {
        Ok(v) => v,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };
    let Some(root) = val.as_object() else {
        let _ = write_simple_error(stream, 400, "request body must be a JSON object").await;
        return;
    };

    if let Err(e) = check_choice_count(&val) {
        let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
        return;
    }
    let add_special = match parse_bool_field(root, "add_special_tokens", false) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };

    let Some(prompt_val) = root.get("prompt") else {
        let _ = write_simple_error(stream, 400, "missing required field 'prompt'").await;
        return;
    };

    let mut prompt_ids: Vec<i32> = Vec::new();
    let prompt_text_opt: Option<String>;
    match prompt_val {
        Value::String(s) => {
            if add_special {
                prompt_ids.push(state.tokenizer.bos_token_id());
            }
            prompt_ids.extend_from_slice(&state.tokenizer.encode_literal(s));
            prompt_text_opt = Some(s.clone());
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                let _ = write_simple_error(stream, 400, "prompt array must not be empty").await;
                return;
            }
            if arr[0].is_string() {
                if arr.len() > 1 {
                    let _ = write_simple_error(
                        stream,
                        400,
                        "Batched string prompts are not supported",
                    )
                    .await;
                    return;
                }
                let s = arr[0].as_str().unwrap_or("");
                if add_special {
                    prompt_ids.push(state.tokenizer.bos_token_id());
                }
                prompt_ids.extend_from_slice(&state.tokenizer.encode_literal(s));
                prompt_text_opt = Some(s.to_string());
            } else {
                if add_special {
                    prompt_ids.push(state.tokenizer.bos_token_id());
                }
                for item in arr {
                    let Some(id) = item.as_i64() else {
                        let _ = write_simple_error(
                            stream,
                            400,
                            "token ID prompt entries must be integers in [0, 129280)",
                        )
                        .await;
                        return;
                    };
                    if !(0..129_280).contains(&id) {
                        let _ = write_simple_error(
                            stream,
                            400,
                            "token ID out of range [0, 129280)",
                        )
                        .await;
                        return;
                    }
                    prompt_ids.push(id as i32);
                }
                prompt_text_opt = None;
            }
        }
        _ => {
            let _ = write_simple_error(
                stream,
                400,
                "prompt must be a string or array of token IDs",
            )
            .await;
            return;
        }
    }

    let include_usage = val["stream_options"]["include_usage"].as_bool().unwrap_or(true);
    let echo = match parse_bool_field(root, "echo", false) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let logprobs_on = match root.get("logprobs") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().map_or(false, |v| v > 0),
        _ => {
            let err = ApiParamError::invalid_param("logprobs", "logprobs must be bool or integer >= 0");
            let _ = write_json_response(stream, 400, &err.to_openai_json()).await;
            return;
        }
    };
    let prompt_logprobs_on = match root.get("prompt_logprobs") {
        None | Some(Value::Null) => false,
        Some(Value::Number(n)) => n.as_i64().map_or(false, |v| v >= 0),
        Some(Value::Bool(b)) => *b,
        _ => {
            let err = ApiParamError::invalid_param(
                "prompt_logprobs",
                "prompt_logprobs must be an integer >= 0",
            );
            let _ = write_json_response(stream, 400, &err.to_openai_json()).await;
            return;
        }
    };

    let want_stream = match parse_bool_field(root, "stream", false) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let sampling = match parse_sampling(root) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let cache_ctrl = match parse_cache_controls(root) {
        Ok(c) => c,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let stops = match parse_openai_stops(root) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let zero_tokens = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .find_map(|k| root.get(*k).filter(|v| !v.is_null()))
        .and_then(|v| v.as_i64())
        == Some(0);
    // Zero means scores without alternatives. The scorer picks its extra token greedily and knows
    // no stop texts, so it only takes over when nothing is to be written.
    let score_only = zero_tokens && val["logprobs"].as_i64() == Some(0);
    let prompt_lp_mode = (echo && (logprobs_on || score_only)) || prompt_logprobs_on;
    let explicit_max = match parse_explicit_max_tokens(
        root,
        &["max_tokens", "max_completion_tokens", "max_output_tokens"],
    ) {
        Ok(m) => m,
        Err(e) => {
            // Allow `max_tokens: 0` strictly for prompt-logprobs / echo NLL evaluation
            if prompt_lp_mode && zero_tokens {
                Some(0)
            } else {
                let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
                return;
            }
        }
    };

    let prompt_len = prompt_ids.len();
    let created = unix_timestamp_secs();
    let model = state.openai_model_name();

    // Prompt Logprobs / NLL Mode (supports max_tokens: 0 and full OpenAI logprobs schema)
    if prompt_lp_mode {
        let include_next = explicit_max != Some(0);
        if prompt_len == 0 || prompt_len + usize::from(include_next) > state.max_model_len() {
            let err = ApiParamError::context_exceeded(format!(
                "prompt length ({prompt_len}) invalid for max_model_len ({})",
                state.max_model_len()
            ));
            let _ = write_json_response(stream, 400, &err.to_openai_json()).await;
            return;
        }
        let req_id = state.driver.alloc_request_id();
        match state.driver.prompt_logprobs(prompt_ids.clone()) {
            Ok((lps, next_tok, next_lp)) => {
                let next_text = if include_next {
                    state.tokenizer.decode(&[next_tok])
                } else {
                    String::new()
                };
                // An added BOS is one of the tokens but not in a text prompt's echo.
                let bos_hidden = add_special && prompt_text_opt.is_some();
                let ptxt = if echo {
                    prompt_text_opt.unwrap_or_else(|| state.tokenizer.decode(&prompt_ids))
                } else {
                    String::new()
                };
                let out_text = format!("{ptxt}{next_text}");

                // Only echoed prompt tokens belong in the completion's logprobs.
                // The separate prompt_logprobs field still covers the full input.
                let echo_len = if echo { prompt_len } else { 0 };
                let total_tok_slots = echo_len + usize::from(include_next);
                let mut tok_strs: Vec<String> = Vec::with_capacity(total_tok_slots);
                let mut text_offsets: Vec<usize> = Vec::with_capacity(total_tok_slots);
                // Offsets count characters of the text. A character can be split over several
                // tokens: each of them points at it.
                let mut cur_off = 0usize;
                let mut decoder = StreamingUtf8Decoder::new();
                for (i, &tid) in prompt_ids.iter().take(echo_len).enumerate() {
                    text_offsets.push(cur_off);
                    // Keep a slot for each token. A split character belongs to the
                    // piece that completes it, just as in streamed decoding.
                    let mut piece = String::new();
                    decoder.push_token(&state.tokenizer, tid, i + 1 == prompt_len, &mut piece);
                    if i > 0 || !bos_hidden {
                        cur_off += piece.chars().count();
                    }
                    tok_strs.push(piece);
                }
                if include_next {
                    text_offsets.push(ptxt.chars().count());
                    tok_strs.push(next_text);
                }

                let mut tok_lps: Vec<Value> = Vec::with_capacity(total_tok_slots);
                for &lp in lps.iter().take(echo_len) {
                    if lp.is_finite() {
                        let rounded = format!("{lp:.7}");
                        tok_lps.push(
                            serde_json::from_str(&rounded).unwrap_or_else(|_| json!(lp)),
                        );
                    } else {
                        tok_lps.push(Value::Null);
                    }
                }
                if include_next {
                    if next_lp.is_finite() {
                        let rounded = format!("{next_lp:.7}");
                        tok_lps.push(
                            serde_json::from_str(&rounded).unwrap_or_else(|_| json!(next_lp)),
                        );
                    } else {
                        tok_lps.push(Value::Null);
                    }
                }

                let mut choice = serde_json::Map::new();
                choice.insert("index".to_string(), json!(0));
                choice.insert("text".to_string(), json!(out_text));
                choice.insert(
                    "logprobs".to_string(),
                    json!({
                        "tokens": tok_strs,
                        "token_logprobs": tok_lps,
                        "text_offset": text_offsets,
                    }),
                );
                if prompt_logprobs_on {
                    let mut plps: Vec<Value> = Vec::with_capacity(prompt_len);
                    for (idx, &lp) in lps.iter().enumerate() {
                        if idx == 0 || !lp.is_finite() {
                            plps.push(Value::Null);
                        } else {
                            let rounded = format!("{lp:.7}");
                            let num_v: Value =
                                serde_json::from_str(&rounded).unwrap_or_else(|_| json!(lp));
                            let mut entry = serde_json::Map::new();
                            entry.insert(
                                prompt_ids[idx].to_string(),
                                json!({ "logprob": num_v }),
                            );
                            plps.push(Value::Object(entry));
                        }
                    }
                    choice.insert("prompt_logprobs".to_string(), Value::Array(plps));
                }
                choice.insert("finish_reason".to_string(), json!("length"));

                let comp_toks = usize::from(include_next);
                let resp = json!({
                    "id": format!("cmpl-ds41-{req_id}"),
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [Value::Object(choice)],
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_len + comp_toks,
                        "prompt_tokens_details": { "cached_tokens": 0 },
                    }
                });
                if want_stream {
                    // The whole answer is ready: one chunk, then the usage as in any other stream.
                    let (mut chunk, mut usage) = (resp.clone(), resp);
                    if let Some(o) = chunk.as_object_mut() {
                        o.shift_remove("usage");
                    }
                    let frames = if include_usage {
                        usage["choices"] = json!([]);
                        format!("data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n")
                    } else {
                        format!("data: {chunk}\n\ndata: [DONE]\n\n")
                    };
                    if req.write_sse_headers(stream).await.is_ok() {
                        let _ = req.write_sse_frame(stream, frames.as_bytes(), true).await;
                    }
                    return;
                }
                let _ = write_json_response(stream, 200, &resp.to_string()).await;
            }
            Err(JANGHT_ERR_MISSING) => {
                let body = json!({
                    "error": {
                        "type": "not_implemented",
                        "message": "loaded engine does not support prompt logprobs",
                    }
                })
                .to_string();
                let _ = write_json_response(stream, 501, &body).await;
            }
            Err(JANGHT_ERR_BUSY | JANGHT_ERR_MEMORY_FLOOR) => {
                let _ = write_simple_error(stream, 503, "engine busy").await;
            }
            Err(rc) => {
                let _ = write_simple_error(
                    stream,
                    500,
                    &format!("prompt_logprobs failed (rc={rc})"),
                )
                .await;
            }
        }
        return;
    }

    // Standard completions generation
    let requested_max = explicit_max.unwrap_or(8_192);
    let max_tokens = match clamp_max_tokens_to_context(requested_max, prompt_len, state.max_model_len()) {
        Ok(m) => m,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };

    let (tail, min_len) = state.completion_tail;
    let completion_bp = completion_breakpoint_for(
        tail,
        min_len,
        cache_ctrl.bypass_cache,
        cache_ctrl.cache_breakpoint,
        prompt_len,
    );
    let spec = SubmitSpec {
        request_id: 0,
        seed: sampling.seed,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        min_p: sampling.min_p,
        repetition_penalty: sampling.repetition_penalty,
        presence_penalty: sampling.presence_penalty,
        frequency_penalty: sampling.frequency_penalty,
        max_tokens,
        reasoning_effort: 0,
        thinking_enabled: false,
        cache_salt_hash: cache_ctrl.cache_salt_hash,
        ignore_eos: cache_ctrl.ignore_eos,
        bypass_cache: cache_ctrl.bypass_cache,
        cache_breakpoint: completion_bp,
    };

    let echo_text = if echo {
        prompt_text_opt.unwrap_or_else(|| state.tokenizer.decode(&prompt_ids))
    } else {
        String::new()
    };
    let ack = match state.driver.submit_checked(spec, prompt_ids, Vec::new(), None, stream.queued_peer_check()) {
        Ok(a) => a,
        Err(_) if stream.is_peer_closed() => return,
        Err(rc) => {
            let (st, msg) = map_openai_submit_error(rc);
            let _ = write_simple_error(stream, st, &msg).await;
            return;
        }
    };

    let req_id = ack.request_id;
    let cached_tokens = ack.cached_tokens;
    let cmpl_id = format!("cmpl-ds41-{req_id}");

    if !want_stream {
        match collect_generation(
            state,
            stream,
            ack,
            prompt_len,
            max_tokens,
            stops,
            false,
            state.req_timeout,
        )
        .await
        {
            Ok(gen) => {
                let finish_reason = if gen.matched_stop.is_some()
                    || gen.finish_reason_code == JANGHT_STOP_EOS
                {
                    "stop"
                } else {
                    "length"
                };
                let resp = json!({
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "text": format!("{echo_text}{}", gen.raw_text),
                        "logprobs": Value::Null,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": gen.completion_tokens,
                        "total_tokens": prompt_len + gen.completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": cached_tokens },
                    }
                });
                let _ = write_json_response(stream, 200, &resp.to_string()).await;
            }
            Err(GenError::Disconnected) => {}
            Err(err) => {
                let status = if matches!(err, GenError::Timeout) { 504 } else { 500 };
                let _ = write_simple_error(stream, status, &err.message()).await;
            }
        }
        return;
    }

    // Streaming legacy completion SSE
    if req.write_sse_headers(stream).await.is_err() {
        state.driver.cancel(req_id);
        return;
    }

    let mut ack = ack;
    let deadline = Instant::now() + state.stream_timeout;
    let wait_step_cap = compute_wait_step_cap(prompt_len, max_tokens);
    let eos_id = state.tokenizer.eos_token_id();
    let has_stops = stops.iter().any(|s| !s.is_empty());
    let mut stop_filter = PostThinkStopFilter::new(stops, false);
    let mut decoder = StreamingUtf8Decoder::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason_code: u8 = 0;
    let mut steps_seen = 0usize;
    let mut finished = false;
    let mut stream_err: Option<GenError> = None;
    let mut delta_buf = String::new();

    if !echo_text.is_empty() {
        let chunk = json!({
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": echo_text, "logprobs": Value::Null, "finish_reason": Value::Null}],
        });
        if req.write_sse_frame(stream, format!("data: {chunk}\n\n").as_bytes(), false)
            .await
            .is_err()
        {
            state.driver.cancel(req_id);
            return;
        }
    }

    while !finished {
        let now = Instant::now();
        if now >= deadline {
            state.driver.cancel(req_id);
            stream_err = Some(GenError::Timeout);
            break;
        }
        let wait_for = (deadline - now).min(PEER_CHECK_INTERVAL);
        match tokio::time::timeout(wait_for, ack.rx.recv()).await {
            Err(_) => {
                if stream.is_peer_closed() {
                    state.driver.cancel(req_id);
                    return;
                }
                continue;
            }
            Ok(None) => {
                state.driver.cancel(req_id);
                stream_err = Some(GenError::Engine(-6));
                break;
            }
            Ok(Some(Err(rc))) => {
                stream_err = Some(GenError::Engine(rc));
                break;
            }
            Ok(Some(Ok(batch))) => {
                steps_seen += 1;
                if steps_seen > wait_step_cap {
                    state.driver.cancel(req_id);
                    stream_err = Some(GenError::Timeout);
                    break;
                }
                for ev in batch.as_slice() {
                    if ev.stop_reason == JANGHT_STOP_CANCELLED {
                        finish_reason_code = JANGHT_STOP_CANCELLED;
                        finished = true;
                        break;
                    }
                    let is_eos = ev.stop_reason == JANGHT_STOP_EOS || ev.token_id == eos_id;
                    completion_tokens += 1;
                    if !is_eos {
                        delta_buf.clear();
                        decoder.push_token(
                            &state.tokenizer,
                            ev.token_id,
                            ev.finished != 0,
                            &mut delta_buf,
                        );
                        let piece = if has_stops {
                            stop_filter.push(&delta_buf)
                        } else {
                            delta_buf.clone()
                        };
                        if !piece.is_empty() {
                            let chunk = json!({
                                "id": cmpl_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [{"index": 0, "text": piece, "logprobs": Value::Null, "finish_reason": Value::Null}],
                            });
                            if req.write_sse_frame(stream, format!("data: {chunk}\n\n").as_bytes(), false)
                                .await
                                .is_err()
                            {
                                state.driver.cancel(req_id);
                                return;
                            }
                        }
                        if has_stops && stop_filter.matched_stop().is_some() {
                            state.driver.cancel(req_id);
                            finish_reason_code = JANGHT_STOP_EOS;
                            finished = true;
                            break;
                        }
                    }
                    if ev.finished != 0 {
                        finish_reason_code = ev.stop_reason;
                        finished = true;
                        break;
                    }
                }
            }
        }
    }

    if let Some(err) = stream_err {
        let payload = json!({
            "error": { "type": "server_error", "code": err.sse_code(), "message": err.message() }
        });
        let _ = req.write_sse_frame(stream, format!("event: error\ndata: {payload}\n\n").as_bytes(), true)
            .await;
        return;
    }

    delta_buf.clear();
    decoder.finish(&mut delta_buf);
    let tail = if has_stops {
        if stop_filter.matched_stop().is_none() {
            let mut s = stop_filter.push(&delta_buf);
            s.push_str(&stop_filter.finish());
            s
        } else {
            String::new()
        }
    } else {
        delta_buf
    };
    if !tail.is_empty() {
        let chunk = json!({
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": tail, "logprobs": Value::Null, "finish_reason": Value::Null}],
        });
        if req.write_sse_frame(stream, format!("data: {chunk}\n\n").as_bytes(), false)
            .await
            .is_err()
        {
            return;
        }
    }

    let finish_reason = if stop_filter.matched_stop().is_some()
        || finish_reason_code == JANGHT_STOP_EOS
    {
        "stop"
    } else {
        "length"
    };
    let fin_chunk = json!({
        "id": cmpl_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "text": "", "logprobs": Value::Null, "finish_reason": finish_reason}],
    });
    if req.write_sse_frame(stream, format!("data: {fin_chunk}\n\n").as_bytes(), false)
        .await
        .is_err()
    {
        return;
    }

    if include_usage {
        let usage_chunk = json!({
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens },
            }
        });
        if req.write_sse_frame(stream, format!("data: {usage_chunk}\n\n").as_bytes(), false)
            .await
            .is_err()
        {
            return;
        }
    }

    let _ = req.write_sse_frame(stream, b"data: [DONE]\n\n", true).await;
}
