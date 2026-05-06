use crate::chat_completions::ChatCompletionsAdapter;
use crate::client_common::Prompt;
use codex_protocol::models::BaseInstructions;
use codex_protocol::models::ContentItem;
use codex_protocol::models::MessagePhase;
use codex_protocol::models::ResponseItem;
use codex_tools::JsonSchema;
use codex_tools::ResponsesApiNamespace;
use codex_tools::ResponsesApiNamespaceTool;
use codex_tools::ResponsesApiTool;
use codex_tools::ToolSpec;
use pretty_assertions::assert_eq;
use serde_json::json;
use std::collections::BTreeMap;

fn object_schema() -> JsonSchema {
    JsonSchema::object(
        BTreeMap::from([(
            "title".to_string(),
            JsonSchema::string(Some("Event title.".to_string())),
        )]),
        Some(vec!["title".to_string()]),
        Some(false.into()),
    )
}

fn mcp_namespace_tool() -> ToolSpec {
    ToolSpec::Namespace(ResponsesApiNamespace {
        name: "mcp__calendar__".to_string(),
        description: "Calendar tools.".to_string(),
        tools: vec![ResponsesApiNamespaceTool::Function(ResponsesApiTool {
            name: "create_event".to_string(),
            description: "Create a calendar event.".to_string(),
            strict: false,
            defer_loading: None,
            parameters: object_schema(),
            output_schema: None,
        })],
    })
}

fn function_tool(name: &str) -> ToolSpec {
    ToolSpec::Function(ResponsesApiTool {
        name: name.to_string(),
        description: format!("Run {name}."),
        strict: false,
        defer_loading: None,
        parameters: object_schema(),
        output_schema: None,
    })
}

fn strict_function_tool(name: &str) -> ToolSpec {
    ToolSpec::Function(ResponsesApiTool {
        name: name.to_string(),
        description: format!("Run {name}."),
        strict: true,
        defer_loading: None,
        parameters: object_schema(),
        output_schema: None,
    })
}

#[test]
fn adapter_maps_developer_skill_messages_to_ordered_system_messages() {
    let prompt = Prompt {
        base_instructions: BaseInstructions {
            text: "Codex base instructions".to_string(),
        },
        input: vec![
            ResponseItem::Message {
                id: None,
                role: "developer".to_string(),
                content: vec![ContentItem::InputText {
                    text: "Skill instructions".to_string(),
                }],
                phase: None,
            },
            ResponseItem::Message {
                id: None,
                role: "user".to_string(),
                content: vec![ContentItem::InputText {
                    text: "Create an event".to_string(),
                }],
                phase: None,
            },
        ],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");

    assert_eq!(built.request.messages[0]["role"], "system");
    assert_eq!(
        built.request.messages[0]["content"],
        "Codex base instructions"
    );
    assert_eq!(built.request.messages[1]["role"], "system");
    assert_eq!(built.request.messages[1]["content"], "Skill instructions");
    assert_eq!(built.request.messages[2]["role"], "user");
}

#[test]
fn adapter_omits_parallel_tool_calls_unless_enabled() {
    let prompt = Prompt {
        tools: vec![function_tool("lookup_order")],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");

    assert_eq!(built.request.parallel_tool_calls, None);

    let prompt = Prompt {
        tools: vec![function_tool("lookup_order")],
        parallel_tool_calls: true,
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");

    assert_eq!(built.request.parallel_tool_calls, Some(true));
}

#[test]
fn adapter_serializes_strict_function_tools() {
    let prompt = Prompt {
        tools: vec![strict_function_tool("lookup_order")],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");

    assert_eq!(built.request.tools[0]["function"]["strict"], true);
}

#[test]
fn adapter_serializes_output_schema_as_chat_response_format() {
    let prompt = Prompt {
        output_schema: Some(json!({
            "type": "object",
            "properties": {
                "status": { "type": "string" }
            },
            "required": ["status"],
            "additionalProperties": false
        })),
        output_schema_strict: true,
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let response_format = built
        .request
        .response_format
        .as_ref()
        .expect("output schema should become response_format");

    assert_eq!(response_format["type"], "json_schema");
    assert_eq!(
        response_format["json_schema"]["name"],
        "codex_output_schema"
    );
    assert_eq!(response_format["json_schema"]["strict"], true);
    assert_eq!(
        response_format["json_schema"]["schema"]["required"],
        json!(["status"])
    );
}

#[test]
fn adapter_accepts_structured_chat_tool_arguments() {
    let prompt = Prompt {
        tools: vec![function_tool("lookup_order")],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let response = serde_json::from_value(json!({
        "id": "chatcmpl-structured-arguments",
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_structured_arguments",
                    "type": "function",
                    "function": {
                        "name": "lookup_order",
                        "arguments": {
                            "title": "Design review"
                        }
                    }
                }]
            }
        }]
    }))
    .expect("structured tool arguments should deserialize");

    let events = ChatCompletionsAdapter::response_to_events(response, &built.tool_name_map);
    let ResponseItem::FunctionCall { arguments, .. } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    }) else {
        panic!("expected function call");
    };

    assert_eq!(arguments, "{\"title\":\"Design review\"}");
}

#[test]
fn adapter_hashes_invalid_chat_tool_names_and_restores_original_name() {
    let prompt = Prompt {
        tools: vec![function_tool("calendar.create/event")],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let safe_name = built.request.tools[0]["function"]["name"]
        .as_str()
        .expect("tool name should be string");

    assert!(safe_name.starts_with("calendar_create_event__"));
    assert!(safe_name.len() <= 64);
    assert_ne!(safe_name, "calendar_create_event");

    let response = serde_json::from_value(json!({
        "id": "chatcmpl-invalid-name",
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_invalid",
                    "type": "function",
                    "function": {
                        "name": safe_name,
                        "arguments": "{\"title\":\"Design review\"}"
                    }
                }]
            }
        }]
    }))
    .expect("valid chat response");

    let events = ChatCompletionsAdapter::response_to_events(response, &built.tool_name_map);
    let ResponseItem::FunctionCall { name, .. } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    }) else {
        panic!("expected function call");
    };

    assert_eq!(name, "calendar.create/event");
}

#[test]
fn adapter_truncates_long_chat_tool_names_and_restores_namespace() {
    let long_namespace = "mcp__very_long_server_name_for_installed_plugin__very_long_domain__";
    let long_name = "create_extremely_verbose_calendar_event_with_project_metadata";
    let prompt = Prompt {
        tools: vec![ToolSpec::Namespace(ResponsesApiNamespace {
            name: long_namespace.to_string(),
            description: "Long namespace tools.".to_string(),
            tools: vec![ResponsesApiNamespaceTool::Function(ResponsesApiTool {
                name: long_name.to_string(),
                description: "Create a calendar event.".to_string(),
                strict: false,
                defer_loading: None,
                parameters: object_schema(),
                output_schema: None,
            })],
        })],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let safe_name = built.request.tools[0]["function"]["name"]
        .as_str()
        .expect("tool name should be string");

    assert!(safe_name.len() <= 64);
    let (_, suffix) = safe_name
        .rsplit_once("__")
        .expect("long tool name should include hash suffix");
    assert_eq!(suffix.len(), 16);
    assert!(suffix.chars().all(|ch| ch.is_ascii_hexdigit()));

    let response = serde_json::from_value(json!({
        "id": "chatcmpl-long-name",
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_long",
                    "type": "function",
                    "function": {
                        "name": safe_name,
                        "arguments": "{\"title\":\"Design review\"}"
                    }
                }]
            }
        }]
    }))
    .expect("valid chat response");

    let events = ChatCompletionsAdapter::response_to_events(response, &built.tool_name_map);
    let ResponseItem::FunctionCall {
        namespace, name, ..
    } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    })
    else {
        panic!("expected function call");
    };

    assert_eq!(namespace.as_deref(), Some(long_namespace));
    assert_eq!(name, long_name);
}

#[test]
fn adapter_flattens_namespace_tools_and_restores_function_call_namespace() {
    let prompt = Prompt {
        tools: vec![mcp_namespace_tool()],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");

    assert_eq!(
        built.request.tools[0]["function"]["name"],
        "mcp__calendar__create_event"
    );

    let response = serde_json::from_value(json!({
        "id": "chatcmpl-1",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "mcp__calendar__create_event",
                        "arguments": "{\"title\":\"Design review\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }))
    .expect("valid chat response");

    let events = ChatCompletionsAdapter::response_to_events(response, &built.tool_name_map);
    let ResponseItem::FunctionCall {
        namespace,
        name,
        arguments,
        call_id,
        ..
    } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    })
    else {
        panic!("expected function call");
    };

    assert_eq!(namespace.as_deref(), Some("mcp__calendar__"));
    assert_eq!(name, "create_event");
    assert_eq!(arguments, "{\"title\":\"Design review\"}");
    assert_eq!(call_id, "call_1");
}

#[test]
fn adapter_disambiguates_flattened_namespace_tool_name_collisions() {
    let prompt = Prompt {
        tools: vec![
            function_tool("foobar"),
            ToolSpec::Namespace(ResponsesApiNamespace {
                name: "foo".to_string(),
                description: "Collision namespace.".to_string(),
                tools: vec![ResponsesApiNamespaceTool::Function(ResponsesApiTool {
                    name: "bar".to_string(),
                    description: "Run namespaced bar.".to_string(),
                    strict: false,
                    defer_loading: None,
                    parameters: object_schema(),
                    output_schema: None,
                })],
            }),
        ],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let plain_name = built.request.tools[0]["function"]["name"]
        .as_str()
        .expect("plain tool name should be string");
    let namespaced_name = built.request.tools[1]["function"]["name"]
        .as_str()
        .expect("namespaced tool name should be string");

    assert_eq!(plain_name, "foobar");
    assert_ne!(namespaced_name, plain_name);
    assert!(namespaced_name.starts_with("foobar__"));
    assert!(namespaced_name.len() <= 64);

    let response = serde_json::from_value(json!({
        "id": "chatcmpl-collision",
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_collision",
                    "type": "function",
                    "function": {
                        "name": namespaced_name,
                        "arguments": "{\"title\":\"Design review\"}"
                    }
                }]
            }
        }]
    }))
    .expect("valid chat response");

    let events = ChatCompletionsAdapter::response_to_events(response, &built.tool_name_map);
    let ResponseItem::FunctionCall {
        namespace, name, ..
    } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    })
    else {
        panic!("expected function call");
    };

    assert_eq!(namespace.as_deref(), Some("foo"));
    assert_eq!(name, "bar");
}

#[test]
fn adapter_restores_local_shell_name_after_safe_name_collision() {
    let prompt = Prompt {
        tools: vec![function_tool("local_shell"), ToolSpec::LocalShell {}],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let plain_name = built.request.tools[0]["function"]["name"]
        .as_str()
        .expect("plain tool name should be string");
    let local_shell_safe_name = built.request.tools[1]["function"]["name"]
        .as_str()
        .expect("local shell tool name should be string");

    assert_eq!(plain_name, "local_shell");
    assert_ne!(local_shell_safe_name, plain_name);

    let response = serde_json::from_value(json!({
        "id": "chatcmpl-local-shell-collision",
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_local_shell",
                    "type": "function",
                    "function": {
                        "name": local_shell_safe_name,
                        "arguments": "{\"command\":[\"pwd\"]}"
                    }
                }]
            }
        }]
    }))
    .expect("valid chat response");

    let events = ChatCompletionsAdapter::response_to_events(response, &built.tool_name_map);
    let ResponseItem::FunctionCall { name, .. } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    }) else {
        panic!("expected function call");
    };

    assert_eq!(name, "local_shell");
}

#[test]
fn adapter_replays_tool_search_call_with_collision_safe_name() {
    let prompt = Prompt {
        tools: vec![
            function_tool("tool_search"),
            ToolSpec::ToolSearch {
                execution: "client".to_string(),
                description: "Search deferred tools.".to_string(),
                parameters: object_schema(),
            },
        ],
        input: vec![ResponseItem::ToolSearchCall {
            id: None,
            call_id: Some("call_search".to_string()),
            status: Some("completed".to_string()),
            execution: "client".to_string(),
            arguments: json!({ "query": "calendar" }),
        }],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let plain_name = built.request.tools[0]["function"]["name"]
        .as_str()
        .expect("plain tool name should be string");
    let tool_search_safe_name = built.request.tools[1]["function"]["name"]
        .as_str()
        .expect("tool search tool name should be string");

    assert_eq!(plain_name, "tool_search");
    assert_ne!(tool_search_safe_name, plain_name);
    let replayed_tool_name = built
        .request
        .messages
        .iter()
        .find_map(|message| {
            message
                .get("tool_calls")
                .and_then(|calls| calls.get(0))
                .and_then(|call| call.get("function"))
                .and_then(|function| function.get("name"))
                .and_then(|name| name.as_str())
        })
        .expect("tool search call should be replayed as an assistant tool call");
    assert_eq!(replayed_tool_name, tool_search_safe_name);
}

#[test]
fn adapter_exposes_tool_search_as_chat_function() {
    let prompt = Prompt {
        tools: vec![ToolSpec::ToolSearch {
            execution: "client".to_string(),
            description: "Search deferred tools.".to_string(),
            parameters: object_schema(),
        }],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");

    assert_eq!(built.request.tools[0]["type"], "function");
    assert_eq!(built.request.tools[0]["function"]["name"], "tool_search");
}

#[test]
fn adapter_appends_tool_search_output_tools_to_chat_tools() {
    let discovered_tool =
        serde_json::to_value(mcp_namespace_tool()).expect("namespace tool should serialize");
    let prompt = Prompt {
        tools: vec![ToolSpec::ToolSearch {
            execution: "client".to_string(),
            description: "Search deferred tools.".to_string(),
            parameters: object_schema(),
        }],
        input: vec![
            ResponseItem::ToolSearchCall {
                id: None,
                call_id: Some("call_search".to_string()),
                status: Some("completed".to_string()),
                execution: "client".to_string(),
                arguments: json!({ "query": "calendar" }),
            },
            ResponseItem::ToolSearchOutput {
                call_id: Some("call_search".to_string()),
                status: "completed".to_string(),
                execution: "client".to_string(),
                tools: vec![discovered_tool],
            },
        ],
        ..Prompt::default()
    };

    let built = ChatCompletionsAdapter::build_request(&prompt, "deepseek-chat")
        .expect("chat request should build");
    let tool_names = built
        .request
        .tools
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap_or_default())
        .collect::<Vec<_>>();

    assert_eq!(
        tool_names,
        vec!["tool_search", "mcp__calendar__create_event"]
    );

    let response = serde_json::from_value(json!({
        "id": "chatcmpl-discovered-tool",
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_discovered",
                    "type": "function",
                    "function": {
                        "name": "mcp__calendar__create_event",
                        "arguments": "{\"title\":\"Design review\"}"
                    }
                }]
            }
        }]
    }))
    .expect("valid chat response");

    let events = ChatCompletionsAdapter::response_to_events(response, &built.tool_name_map);
    let ResponseItem::FunctionCall {
        namespace, name, ..
    } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    })
    else {
        panic!("expected function call");
    };

    assert_eq!(namespace.as_deref(), Some("mcp__calendar__"));
    assert_eq!(name, "create_event");
}

#[test]
fn adapter_marks_text_without_tools_as_final_answer() {
    let response = serde_json::from_value(json!({
        "id": "chatcmpl-2",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Done",
                "tool_calls": null
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5
        }
    }))
    .expect("valid chat response");

    let events = ChatCompletionsAdapter::response_to_events(response, &Default::default());
    let ResponseItem::Message { phase, content, .. } = (match &events[0] {
        codex_api::ResponseEvent::OutputItemDone(item) => item,
        other => panic!("expected output item, got {other:?}"),
    }) else {
        panic!("expected assistant message");
    };

    assert_eq!(phase, &Some(MessagePhase::FinalAnswer));
    assert_eq!(
        content,
        &vec![ContentItem::OutputText {
            text: "Done".to_string()
        }]
    );
}
