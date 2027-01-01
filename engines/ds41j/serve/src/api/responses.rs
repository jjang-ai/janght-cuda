//! OpenAI Responses API (`POST /v1/responses`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`) — JSON & live SSE.

use crate::api::{
    collect_generation, map_openai_submit_error, unix_timestamp_secs, GenError, ServerState,
    ReasoningTokens, SsePacer, StoredResponse,
};
use crate::driver::compute_wait_step_cap;
use crate::dsml::{
    parse_with_parser, PostThinkStopFilter, StreamEvent, StreamingDsmlParser,
};
use crate::ffi::{SubmitSpec, JANGHT_STOP_CANCELLED, JANGHT_STOP_EOS};
use crate::http::{
    write_json_response, write_simple_error, ParsedHttpRequest,
    PeerDisconnectCheck, PEER_CHECK_INTERVAL,
};
use crate::json_fsm::{parse_response_format, ConstrainedMasker};
use crate::params::{
    auto_shared_prefix_breakpoint, clamp_max_tokens_to_context, default_openai_max_tokens,
    parse_bool_field, parse_cache_controls, parse_explicit_max_tokens, parse_json_strict,
    parse_openai_stops, parse_render_opts, parse_responses_input_after, parse_sampling,
    parse_tool_choice, parse_tools, resolve_openai_thinking,
};
use crate::template::{
    encode_messages_1214_with_opts, ChatMessage, ChatRole, ContentBlock, ToolCallSpec,
};
use crate::tokenizer::StreamingUtf8Decoder;
use crate::vision::{prepare_request_images, RawImageSource, VisionError};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncRead, AsyncWrite};

fn response_not_found_json(id: &str) -> String {
    json!({
        "error": {
            "type": "invalid_request_error",
            "code": "response_not_found",
            "message": format!("Response with id '{id}' not found."),
        }
    })
    .to_string()
}

pub async fn handle_get_response<S: AsyncRead + AsyncWrite + Unpin>(
    state: &Arc<ServerState>,
    resp_id: &str,
    stream: &mut S,
) {
    if let Some(item) = state.response_store.get(resp_id) {
        let _ = write_json_response(stream, 200, &item.response_json.to_string()).await;
    } else {
        let _ = write_json_response(stream, 404, &response_not_found_json(resp_id)).await;
    }
}

pub async fn handle_delete_response<S: AsyncRead + AsyncWrite + Unpin>(
    state: &Arc<ServerState>,
    resp_id: &str,
    stream: &mut S,
) {
    if state.response_store.remove(resp_id).is_some() {
        let body = json!({
            "id": resp_id,
            "object": "response.deleted",
            "deleted": true,
        })
        .to_string();
        let _ = write_json_response(stream, 200, &body).await;
    } else {
        let _ = write_json_response(stream, 404, &response_not_found_json(resp_id)).await;
    }
}

fn estimate_stored_bytes(resp: &Value, msgs: &[ChatMessage], images: &[RawImageSource]) -> usize {
    let mut bytes = resp.to_string().len() + 128;
    for im in images {
        bytes += match im {
            RawImageSource::DataUrl(url) => url.len(),
            RawImageSource::Base64 { data, .. } => data.len(),
        };
    }
    for m in msgs {
        for b in &m.blocks {
            if let ContentBlock::Text(t) = b {
                bytes += t.len();
            }
        }
        if let Some(r) = &m.reasoning {
            bytes += r.len();
        }
        for tc in &m.tool_calls {
            bytes += tc.name.len() + tc.arguments.to_string().len();
        }
    }
    bytes
}

fn build_assistant_clean_msg(
    content: &str,
    reasoning: &str,
    tool_calls: &[(String, String)],
) -> ChatMessage {
    let mut blocks = Vec::new();
    if !content.is_empty() {
        blocks.push(ContentBlock::Text(content.to_string()));
    }
    let tcs = tool_calls
        .iter()
        .map(|(name, args)| ToolCallSpec {
            name: name.clone(),
            arguments: serde_json::from_str::<Value>(args)
                .unwrap_or_else(|_| Value::String(args.clone())),
        })
        .collect();
    ChatMessage {
        role: ChatRole::Assistant,
        blocks,
        reasoning: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning.to_string())
        },
        tool_calls: tcs,
    }
}

fn response_status(
    matched_stop: bool,
    truncated_tool_call: bool,
    tool_calls_count: usize,
    finish_reason_code: u8,
) -> &'static str {
    if matched_stop
        || (!truncated_tool_call && (finish_reason_code == JANGHT_STOP_EOS || tool_calls_count > 0))
    {
        "completed"
    } else {
        "incomplete"
    }
}

fn incomplete_details(status: &str, stopped: bool) -> Value {
    if status == "incomplete" && !stopped {
        json!({ "reason": "max_output_tokens" })
    } else {
        Value::Null
    }
}

pub async fn handle_responses<S: AsyncRead + AsyncWrite + Unpin + PeerDisconnectCheck>(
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
        &["max_output_tokens", "max_completion_tokens", "max_tokens"],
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
    let want_store = match parse_bool_field(root, "store", true) {
        Ok(b) => b,
        Err(e) => {
            let _ = write_json_response(stream, 400, &e.to_openai_json()).await;
            return;
        }
    };
    let explicit_instructions = root
        .get("instructions")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let prev_resp = match root.get("previous_response_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(pid)) => {
            if let Some(found) = state.response_store.get(pid) {
                Some(found)
            } else {
                let _ = write_json_response(stream, 404, &response_not_found_json(pid)).await;
                return;
            }
        }
        Some(_) => {
            let _ = write_simple_error(stream, 400, "previous_response_id must be a string").await;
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
    let earlier_calls: Vec<&str> = prev_resp
        .iter()
        .filter_map(|p| p.response_json["output"].as_array())
        .flatten()
        .filter(|item| item["status"] == "completed")
        .filter_map(|item| item["call_id"].as_str())
        .collect();
    let (parsed_messages, new_images) = match parse_responses_input_after(
        root,
        state.vision_enabled,
        &earlier_calls,
    ) {
        Ok(r) => r,
        Err(e) => {
            let _ = write_simple_error(stream, 400, &e).await;
            return;
        }
    };
    // Combine previous conversation turns (snapshotted clean before prompt/tool injection)
    // with the new input turns, preserving or overriding `instructions`.
    // An explicit empty string clears the old instructions without adding a system message.
    let effective_instructions = explicit_instructions
        .clone()
        .or_else(|| prev_resp.as_ref().and_then(|p| p.instructions.clone()))
        .filter(|s| !s.is_empty());
    let messages: Vec<ChatMessage> = if let Some(prev) = &prev_resp {
        let mut combined: Vec<ChatMessage> = Vec::new();
        if let Some(inst) = &effective_instructions {
            combined.push(ChatMessage {
                role: ChatRole::System,
                blocks: vec![ContentBlock::Text(inst.clone())],
                reasoning: None,
                tool_calls: Vec::new(),
            });
        }
        // The instructions, where there are any, are the first message of either list. Other
        // system and developer messages belong to the conversation.
        let first = |instructions: &Option<String>| {
            usize::from(instructions.as_ref().is_some_and(|s| !s.is_empty()))
        };
        combined.extend(prev.clean_messages.iter().skip(first(&prev.instructions)).cloned());
        combined.extend(parsed_messages.into_iter().skip(first(&explicit_instructions)));
        combined
    } else {
        parsed_messages
    };
    // The earlier turns still show their pictures.
    let mut raw_images = prev_resp.as_ref().map_or_else(Vec::new, |p| p.images.clone());
    raw_images.extend(new_images);
    // Snapshot clean messages BEFORE template/tool injection for stateful chaining.
    let clean_input_messages = messages.clone();

    let mut prepared_images = if raw_images.is_empty() {
        Vec::new()
    } else {
        match prepare_request_images(&raw_images) {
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
        &messages,
        &tools,
        &tool_choice,
        thinking_enabled,
        reasoning_effort,
        false,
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
    let cache_breakpoint = auto_shared_prefix_breakpoint(
        &prompt_ids,
        &state.tokenizer,
        !prepared_images.is_empty(),
        cache_ctrl.bypass_cache,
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
    let created_at = unix_timestamp_secs();
    let model = state.openai_model_name();
    // Two drivers started in the same second can issue the same request number.
    let resp_id = format!("resp_ds41_{:032x}", rand::random::<u128>());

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
                let mut parsed = parse_with_parser(&gen.raw_text, parser, gen.matched_stop.is_some());
                let stopped_call = gen.matched_stop.is_some() && !parsed.unfinished_call.is_empty();
                let cut_in_text = gen.matched_stop.is_none() && parsed.show_unfinished_call();
                let status = response_status(
                    gen.matched_stop.is_some() && !stopped_call,
                    parsed.truncated_tool_call,
                    parsed.tool_calls.len(),
                    gen.finish_reason_code,
                );
                let mut output: Vec<Value> = Vec::new();
                if !parsed.reasoning.is_empty() {
                    output.push(json!({
                        "id": format!("rs_ds41_{req_id}"),
                        "type": "reasoning",
                        "status": "completed",
                        "summary": [{"type": "summary_text", "text": parsed.reasoning}],
                    }));
                }
                let message = |text: &str, calls: usize| {
                    let id = if calls == 0 {
                        format!("msg_ds41_{req_id}")
                    } else {
                        format!("msg_ds41_{req_id}_{calls}")
                    };
                    let has_cut = cut_in_text || (stopped_call && calls == parsed.tool_calls.len());
                    json!({
                        "id": id,
                        "type": "message",
                        "status": if parsed.truncated_tool_call && !has_cut { "completed" } else { status },
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    })
                };
                // Preserve the single text fallback for a cut call or an empty reply.
                if cut_in_text || parsed.segments.is_empty() {
                    output.push(message(&parsed.content, 0));
                }
                let mut idx = 0;
                for segment in &parsed.segments {
                    let tc = match segment {
                        crate::dsml::OrderedSegment::Text(text) => {
                            if !cut_in_text {
                                output.push(message(text, idx));
                            }
                            continue;
                        }
                        crate::dsml::OrderedSegment::ToolCall(tc) => tc,
                    };
                    output.push(json!({
                        "id": format!("fc_ds41_{req_id}_{idx}"),
                        "type": "function_call",
                        "status": "completed",
                        "call_id": format!("call_{req_id}_{idx}"),
                        "name": tc.name,
                        "arguments": tc.arguments_json,
                    }));
                    idx += 1;
                }
                let resp = json!({
                    "id": resp_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": status,
                    "incomplete_details": incomplete_details(status, gen.matched_stop.is_some()),
                    "model": model,
                    "instructions": effective_instructions,
                    "previous_response_id": prev_resp.as_ref().map(|p| p.id.as_str()),
                    "output": output,
                    "usage": {
                        "input_tokens": prompt_len,
                        "input_tokens_details": { "cached_tokens": cached_tokens },
                        "output_tokens": gen.completion_tokens,
                        "output_tokens_details": { "reasoning_tokens": gen.reasoning_tokens },
                        "total_tokens": prompt_len + gen.completion_tokens,
                    }
                });
                if want_store {
                    let mut next_clean = clean_input_messages;
                    let tcs: Vec<(String, String)> = parsed
                        .tool_calls
                        .iter()
                        .map(|tc| (tc.name.clone(), tc.arguments_json.clone()))
                        .collect();
                    next_clean.push(build_assistant_clean_msg(
                        &parsed.content,
                        &parsed.reasoning,
                        &tcs,
                    ));
                    let approx_bytes = estimate_stored_bytes(&resp, &next_clean, &raw_images);
                    state.response_store.insert(StoredResponse {
                        id: resp_id.clone(),
                        response_json: resp.clone(),
                        clean_messages: next_clean,
                        images: raw_images,
                        instructions: effective_instructions,
                        approx_bytes,
                    });
                }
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

    // Live Responses SSE streaming
    if req.write_sse_headers(stream).await.is_err() {
        state.driver.cancel(req_id);
        return;
    }

    let base_resp = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "in_progress",
        "model": model,
        "output": [],
    });
    for ev_name in ["response.created", "response.in_progress"] {
        let frame = format!(
            "event: {ev_name}\ndata: {}\n\n",
            json!({"type": ev_name, "response": base_resp})
        );
        if req.write_sse_frame(stream, frame.as_bytes(), false).await.is_err() {
            state.driver.cancel(req_id);
            return;
        }
    }

    let mut ack = ack;
    let deadline = Instant::now() + state.stream_timeout;
    let wait_step_cap = compute_wait_step_cap(prompt_len, max_tokens);
    let eos_id = state.tokenizer.eos_token_id();
    let has_stops = stops.iter().any(|s| !s.is_empty());
    parser.hold_calls_for_stops(has_stops);
    let mut stop_filter = PostThinkStopFilter::new(stops, encoded.output_starts_in_thinking);
    let mut decoder = StreamingUtf8Decoder::new();

    let mut next_output_idx: usize = 0;
    let mut assembled_output: Vec<Value> = Vec::new();

    let mut rs_open: Option<(usize, String)> = None;
    let mut msg_open: Option<(usize, String, String)> = None; // (out_idx, id, text)
    let mut fc_open: Option<(usize, usize, String, String)> = None; // (out_idx, tool_idx, name, args)
    let mut full_reasoning = String::new();

    let mut completion_tokens = 0usize;
    let mut reasoning = ReasoningTokens::new(encoded.output_starts_in_thinking);
    let mut finish_reason_code: u8 = 0;
    let mut steps_seen = 0usize;
    let mut finished = false;
    let mut stream_err: Option<GenError> = None;
    let mut events_buf: Vec<StreamEvent> = Vec::new();
    let mut token_delta = String::new();

    // If a call is cut short, the next turn needs the original text, not a
    // reconstructed call made from the partial JSON sent to the stream.
    let mut raw = String::new();

    let mut sse_pacer = SsePacer::from_env();
    macro_rules! send_ev {
        ($name:expr, $payload:expr) => {{
            if $name.ends_with(".delta") {
                sse_pacer.pace_before_delta(state.driver.active_prefills()).await;
            }
            let frame = format!("event: {}\ndata: {}\n\n", $name, $payload);
            if req.write_sse_frame(stream, frame.as_bytes(), false).await.is_err() {
                state.driver.cancel(req_id);
                return;
            }
        }};
    }

    macro_rules! close_reasoning {
        () => {{
            if let Some((out_idx, text)) = rs_open.take() {
                let rs_id = format!("rs_ds41_{req_id}");
                send_ev!(
                    "response.reasoning_summary_text.done",
                    json!({
                        "type": "response.reasoning_summary_text.done",
                        "item_id": rs_id,
                        "output_index": out_idx,
                        "summary_index": 0,
                        "text": text,
                    })
                );
                let item = json!({
                    "id": rs_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": text}],
                });
                send_ev!(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": out_idx,
                        "item": item,
                    })
                );
                assembled_output.push(item);
            }
        }};
    }

    macro_rules! close_message {
        ($status:expr) => {{
            if let Some((out_idx, msg_id, text)) = msg_open.take() {
                send_ev!(
                    "response.output_text.done",
                    json!({
                        "type": "response.output_text.done",
                        "item_id": msg_id,
                        "output_index": out_idx,
                        "content_index": 0,
                        "text": text,
                    })
                );
                let part = json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                });
                send_ev!(
                    "response.content_part.done",
                    json!({
                        "type": "response.content_part.done",
                        "item_id": msg_id,
                        "output_index": out_idx,
                        "content_index": 0,
                        "part": part,
                    })
                );
                let item = json!({
                    "id": msg_id,
                    "type": "message",
                    "status": $status,
                    "role": "assistant",
                    "content": [part],
                });
                send_ev!(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": out_idx,
                        "item": item,
                    })
                );
                assembled_output.push(item);
            }
        }};
    }

    macro_rules! close_fc {
        () => {{
            if let Some((out_idx, tidx, name, args)) = fc_open.take() {
                let fc_id = format!("fc_ds41_{req_id}_{tidx}");
                let call_id = format!("call_{req_id}_{tidx}");
                send_ev!(
                    "response.function_call_arguments.done",
                    json!({
                        "type": "response.function_call_arguments.done",
                        "name": name,
                        "item_id": fc_id,
                        "output_index": out_idx,
                        "arguments": args,
                    })
                );
                // A partial raw parameter can itself end with a brace.
                let whole = parser.call_closed(tidx) && serde_json::from_str::<Value>(&args).is_ok();
                let item = json!({
                    "id": fc_id,
                    "type": "function_call",
                    "status": if whole { "completed" } else { "incomplete" },
                    "call_id": call_id,
                    "name": name,
                    "arguments": args,
                });
                send_ev!(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "output_index": out_idx,
                        "item": item,
                    })
                );
                assembled_output.push(item);
            }
        }};
    }

    macro_rules! flush_events {
        () => {{
            let ready = parser.ready_len(&mut events_buf);
            for ev in events_buf.drain(..ready) {
                match ev {
                    StreamEvent::ReasoningDelta(d) if !d.is_empty() => {
                        full_reasoning.push_str(&d);
                        if rs_open.is_none() {
                            let out_idx = next_output_idx;
                            next_output_idx += 1;
                            let rs_id = format!("rs_ds41_{req_id}");
                            send_ev!(
                                "response.output_item.added",
                                json!({
                                    "type": "response.output_item.added",
                                    "output_index": out_idx,
                                    "item": {
                                        "id": rs_id,
                                        "type": "reasoning",
                                        "status": "in_progress",
                                        "summary": [],
                                    }
                                })
                            );
                            rs_open = Some((out_idx, String::new()));
                        }
                        if let Some((out_idx, ref mut acc)) = rs_open {
                            acc.push_str(&d);
                            send_ev!(
                                "response.reasoning_summary_text.delta",
                                json!({
                                    "type": "response.reasoning_summary_text.delta",
                                    "item_id": format!("rs_ds41_{req_id}"),
                                    "output_index": out_idx,
                                    "summary_index": 0,
                                    "delta": d,
                                })
                            );
                        }
                    }
                    StreamEvent::TextDelta(d) if !d.is_empty() => {
                        close_reasoning!();
                        close_fc!();
                        if msg_open.is_none() {
                            let out_idx = next_output_idx;
                            next_output_idx += 1;
                            let msg_id = format!("msg_ds41_{req_id}_{out_idx}");
                            send_ev!(
                                "response.output_item.added",
                                json!({
                                    "type": "response.output_item.added",
                                    "output_index": out_idx,
                                    "item": {
                                        "id": msg_id,
                                        "type": "message",
                                        "status": "in_progress",
                                        "role": "assistant",
                                        "content": [],
                                    }
                                })
                            );
                            send_ev!(
                                "response.content_part.added",
                                json!({
                                    "type": "response.content_part.added",
                                    "item_id": msg_id,
                                    "output_index": out_idx,
                                    "content_index": 0,
                                    "part": {"type": "output_text", "text": "", "annotations": []},
                                })
                            );
                            msg_open = Some((out_idx, msg_id, String::new()));
                        }
                        if let Some((out_idx, ref msg_id, ref mut acc)) = msg_open {
                            acc.push_str(&d);
                            send_ev!(
                                "response.output_text.delta",
                                json!({
                                    "type": "response.output_text.delta",
                                    "item_id": msg_id,
                                    "output_index": out_idx,
                                    "content_index": 0,
                                    "delta": d,
                                })
                            );
                        }
                    }
                    StreamEvent::ToolStart { index, name } => {
                        close_reasoning!();
                        close_message!("completed");
                        close_fc!();
                        let out_idx = next_output_idx;
                        next_output_idx += 1;
                        let fc_id = format!("fc_ds41_{req_id}_{index}");
                        let call_id = format!("call_{req_id}_{index}");
                        send_ev!(
                            "response.output_item.added",
                            json!({
                                "type": "response.output_item.added",
                                "output_index": out_idx,
                                "item": {
                                    "id": fc_id,
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": call_id,
                                    "name": name,
                                    "arguments": "",
                                }
                            })
                        );
                        fc_open = Some((out_idx, index, name, String::new()));
                    }
                    StreamEvent::ToolArgsDelta { json_delta, .. } if !json_delta.is_empty() => {
                        if let Some((out_idx, tidx, _, ref mut acc)) = fc_open {
                            acc.push_str(&json_delta);
                            send_ev!(
                                "response.function_call_arguments.delta",
                                json!({
                                    "type": "response.function_call_arguments.delta",
                                    "item_id": format!("fc_ds41_{req_id}_{tidx}"),
                                    "output_index": out_idx,
                                    "delta": json_delta,
                                })
                            );
                        }
                    }
                    StreamEvent::ToolEnd { .. } => {
                        close_fc!();
                    }
                    _ => {}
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
                        reasoning.push(&state.tokenizer, ev.token_id);
                        token_delta.clear();
                        decoder.push_token(
                            &state.tokenizer,
                            ev.token_id,
                            ev.finished != 0,
                            &mut token_delta,
                        );
                        if !token_delta.is_empty() {
                            if want_store && encoded.tools_active {
                                raw.push_str(&token_delta);
                            }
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
            "error": { "type": "server_error", "code": err.sse_code(), "message": err.message() }
        });
        let _ = req.write_sse_frame(stream, format!("event: error\ndata: {payload}\n\n").as_bytes(), true)
            .await;
        return;
    }

    token_delta.clear();
    decoder.finish(&mut token_delta);
    if want_store && encoded.tools_active {
        raw.push_str(&token_delta);
    }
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
    let stopped_call = parser.finish_stream(stop_filter.matched_stop().is_some(), &mut events_buf);
    flush_events!();
    let status = response_status(
        stop_filter.matched_stop().is_some() && !stopped_call,
        parser.truncated_tool_call(),
        parser.completed_tool_calls(),
        finish_reason_code,
    );
    close_reasoning!();
    close_message!(status);
    close_fc!();

    let final_ev_name = if status == "completed" {
        "response.completed"
    } else {
        "response.incomplete"
    };
    let final_resp = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "incomplete_details": incomplete_details(status, stop_filter.matched_stop().is_some()),
        "model": model,
        "instructions": effective_instructions,
        "previous_response_id": prev_resp.as_ref().map(|p| p.id.as_str()),
        "output": assembled_output,
        "usage": {
            "input_tokens": prompt_len,
            "input_tokens_details": { "cached_tokens": cached_tokens },
            "output_tokens": completion_tokens,
            "output_tokens_details": { "reasoning_tokens": reasoning.count },
            "total_tokens": prompt_len + completion_tokens,
        }
    });
    if want_store {
        let mut next_clean = clean_input_messages;
        let mut content_acc = String::new();
        let mut tcs_acc: Vec<(String, String)> = Vec::new();
        for item in final_resp
            .get("output")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
        {
            match item.get("type").and_then(|v| v.as_str()) {
                Some("message") => {
                    if let Some(parts) = item.get("content").and_then(|v| v.as_array()) {
                        for p in parts {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                content_acc.push_str(t);
                            }
                        }
                    }
                }
                Some("function_call") if item["status"] == "completed" => {
                    let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let args = item.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                    tcs_acc.push((name.to_string(), args.to_string()));
                }
                _ => {}
            }
        }
        if encoded.tools_active && stop_filter.matched_stop().is_none() {
            let cut = parser.unfinished_call(&raw).trim_end();
            if !cut.is_empty() {
                if !content_acc.is_empty() {
                    content_acc.push_str("\n\n");
                }
                content_acc.push_str(cut);
            }
        }
        next_clean.push(build_assistant_clean_msg(&content_acc, &full_reasoning, &tcs_acc));
        let approx_bytes = estimate_stored_bytes(&final_resp, &next_clean, &raw_images);
        state.response_store.insert(StoredResponse {
            id: resp_id.clone(),
            response_json: final_resp.clone(),
            clean_messages: next_clean,
            images: raw_images,
            instructions: effective_instructions,
            approx_bytes,
        });
    }
    let frame = format!(
        "event: {final_ev_name}\ndata: {}\n\n",
        json!({"type": final_ev_name, "response": final_resp})
    );
    let _ = req.write_sse_frame(stream, frame.as_bytes(), true).await;
}
