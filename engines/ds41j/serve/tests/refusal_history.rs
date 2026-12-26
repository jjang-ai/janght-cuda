use janght_serve::params::{parse_chat_conversation, parse_responses_input};
use janght_serve::template::{encode_messages_1214, ChatMessage, ToolChoiceMode};
use serde_json::json;

fn rendered(messages: &[ChatMessage]) -> String {
    encode_messages_1214(messages, &[], &ToolChoiceMode::None, false, 0, false)
        .unwrap()
        .prompt
        .text
}

#[test]
fn chat_keeps_refusal_text_once() {
    let text = "I cannot open that file.";
    let parse = |assistant| {
        let req = json!({"messages": [
            {"role":"user","content":"Read the file."}, assistant,
            {"role":"user","content":"Why?"}
        ]});
        let chat = parse_chat_conversation(req.as_object().unwrap(), false, false).unwrap();
        rendered(&chat.messages)
    };
    let expected = parse(json!({"role":"assistant","content":text}));
    assert_eq!(parse(json!({"role":"assistant","content":null,"refusal":text})), expected);
    assert_eq!(parse(json!({"role":"assistant","content":[{"type":"refusal","refusal":text}]})), expected);
    assert_eq!(parse(json!({"role":"assistant","content":text,"refusal":text})), expected);
}

#[test]
fn responses_keeps_refusal_between_other_parts() {
    let req = json!({"input": [
        {"role":"user","content":"Read the file."},
        {"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"First."},
            {"type":"refusal","refusal":"I cannot open that file."},
            {"type":"output_text","text":"Last."}
        ]},
        {"role":"user","content":"Why?"}
    ]});
    let (messages, _) = parse_responses_input(req.as_object().unwrap(), false).unwrap();
    assert!(rendered(&messages).contains("First.\n\nI cannot open that file.\n\nLast."));
}
