use std::collections::HashMap;

use codex_api::ResponseEvent;
use codex_protocol::error::Result as CodexResult;
use codex_protocol::models::ContentItem;
use codex_protocol::models::FunctionCallOutputPayload;
use codex_protocol::models::MessagePhase;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;
use codex_tools::FreeformTool;
use codex_tools::LoadableToolSpec;
use codex_tools::ResponsesApiNamespace;
use codex_tools::ResponsesApiNamespaceTool;
use codex_tools::ResponsesApiTool;
use codex_tools::ToolSpec;
use codex_tools::coalesce_loadable_tool_specs;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::client_common::Prompt;
use crate::client_common::ResponseStream;
use serde::Deserializer;
use serde::de::Error as SerdeDeError;

const CHAT_COMPLETIONS_RESPONSE_CHANNEL_CAPACITY: usize = 1600;
const CHAT_COMPLETIONS_TOOL_NAME_MAX_CHARS: usize = 64;
const CHAT_COMPLETIONS_TOOL_NAME_HASH_SUFFIX_CHARS: usize = 18;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct ChatCompletionsRequest {
    pub(crate) model: String,
    pub(crate) messages: Vec<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) tools: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_choice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) response_format: Option<Value>,
    pub(crate) stream: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BuiltChatCompletionsRequest {
    pub(crate) request: ChatCompletionsRequest,
    pub(crate) tool_name_map: ToolNameMap,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ToolNameMap {
    entries: HashMap<String, ToolNameMapEntry>,
    safe_names_by_original: HashMap<String, String>,
}

impl ToolNameMap {
    fn insert(&mut self, entry: ToolNameMapEntry) {
        self.safe_names_by_original.insert(
            original_tool_key(entry.namespace.as_deref(), &entry.name),
            entry.safe_name.clone(),
        );
        self.entries.insert(entry.safe_name.clone(), entry);
    }

    fn get(&self, safe_name: &str) -> Option<&ToolNameMapEntry> {
        self.entries.get(safe_name)
    }

    fn contains_safe_name(&self, safe_name: &str) -> bool {
        self.entries.contains_key(safe_name)
    }

    fn safe_name_for(&self, namespace: Option<&str>, name: &str) -> Option<&str> {
        self.safe_names_by_original
            .get(&original_tool_key(namespace, name))
            .map(String::as_str)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ToolNameMapEntry {
    safe_name: String,
    namespace: Option<String>,
    name: String,
    kind: ChatToolKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatToolKind {
    Function,
    ToolSearch,
    Freeform,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatCompletionsResponse {
    id: String,
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatAssistantMessage,
}

#[derive(Debug, Deserialize)]
struct ChatAssistantMessage {
    #[serde(default)]
    content: Option<Value>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatToolCall>>,
}

#[derive(Debug, Deserialize)]
struct ChatToolCall {
    id: String,
    function: ChatToolCallFunction,
}

#[derive(Debug, Deserialize)]
struct ChatToolCallFunction {
    name: String,
    #[serde(default, deserialize_with = "deserialize_chat_tool_arguments")]
    arguments: String,
}

#[derive(Debug, Deserialize)]
struct ChatUsage {
    prompt_tokens: i64,
    completion_tokens: i64,
    total_tokens: i64,
    #[serde(default)]
    prompt_tokens_details: Option<ChatPromptTokensDetails>,
    #[serde(default)]
    completion_tokens_details: Option<ChatCompletionTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct ChatPromptTokensDetails {
    #[serde(default)]
    cached_tokens: i64,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionTokensDetails {
    #[serde(default)]
    reasoning_tokens: i64,
}

pub(crate) struct ChatCompletionsAdapter;

impl ChatCompletionsAdapter {
    pub(crate) fn build_request(
        prompt: &Prompt,
        model: &str,
    ) -> CodexResult<BuiltChatCompletionsRequest> {
        let mut tool_name_map = ToolNameMap::default();
        let mut tools = Vec::new();
        for tool in &prompt.tools {
            append_tool_as_chat_tools(&mut tools, &mut tool_name_map, tool)?;
        }
        let formatted_input = prompt.get_formatted_input();
        append_tool_search_output_tools(&mut tools, &mut tool_name_map, &formatted_input)?;

        let mut messages = Vec::new();
        if !prompt.base_instructions.text.trim().is_empty() {
            messages.push(json!({
                "role": "system",
                "content": &prompt.base_instructions.text,
            }));
        }

        for item in formatted_input {
            append_response_item_as_chat_messages(&mut messages, item, &tool_name_map);
        }

        let has_tools = !tools.is_empty();
        Ok(BuiltChatCompletionsRequest {
            request: ChatCompletionsRequest {
                model: model.to_string(),
                messages,
                tools,
                tool_choice: has_tools.then(|| "auto".to_string()),
                parallel_tool_calls: (has_tools && prompt.parallel_tool_calls).then_some(true),
                response_format: prompt.output_schema.as_ref().map(|schema| {
                    json!({
                        "type": "json_schema",
                        "json_schema": {
                            "name": "codex_output_schema",
                            "schema": schema,
                            "strict": prompt.output_schema_strict,
                        }
                    })
                }),
                stream: false,
            },
            tool_name_map,
        })
    }

    pub(crate) fn response_to_events(
        response: ChatCompletionsResponse,
        tool_name_map: &ToolNameMap,
    ) -> Vec<ResponseEvent> {
        let mut events = Vec::new();
        let mut emitted_tool_call = false;

        for choice in response.choices {
            let ChatAssistantMessage {
                content,
                tool_calls,
            } = choice.message;

            if let Some(text) = chat_content_to_text(content.as_ref())
                && !text.trim().is_empty()
            {
                let phase = if tool_calls.as_ref().is_some_and(|calls| !calls.is_empty()) {
                    Some(MessagePhase::Commentary)
                } else {
                    Some(MessagePhase::FinalAnswer)
                };
                events.push(ResponseEvent::OutputItemDone(ResponseItem::Message {
                    id: None,
                    role: "assistant".to_string(),
                    content: vec![ContentItem::OutputText { text }],
                    phase,
                }));
            }

            for tool_call in tool_calls.unwrap_or_default() {
                emitted_tool_call = true;
                events.push(ResponseEvent::OutputItemDone(restore_tool_call(
                    tool_call,
                    tool_name_map,
                )));
            }
        }

        events.push(ResponseEvent::Completed {
            response_id: response.id,
            token_usage: response.usage.map(Into::into),
            end_turn: Some(!emitted_tool_call),
        });
        events
    }

    pub(crate) fn response_value_to_stream(
        response: Value,
        tool_name_map: ToolNameMap,
    ) -> CodexResult<ResponseStream> {
        let response = serde_json::from_value::<ChatCompletionsResponse>(response)?;
        Ok(events_to_response_stream(Self::response_to_events(
            response,
            &tool_name_map,
        )))
    }
}

fn append_tool_search_output_tools(
    tools: &mut Vec<Value>,
    tool_name_map: &mut ToolNameMap,
    input: &[ResponseItem],
) -> CodexResult<()> {
    let discovered_tools = input
        .iter()
        .filter_map(|item| match item {
            ResponseItem::ToolSearchOutput { tools, .. } => Some(tools),
            _ => None,
        })
        .flatten()
        .filter_map(|tool| serde_json::from_value::<LoadableToolSpec>(tool.clone()).ok());

    for tool in coalesce_loadable_tool_specs(discovered_tools) {
        append_loadable_tool_as_chat_tools(tools, tool_name_map, tool)?;
    }
    Ok(())
}

fn append_loadable_tool_as_chat_tools(
    tools: &mut Vec<Value>,
    tool_name_map: &mut ToolNameMap,
    tool: LoadableToolSpec,
) -> CodexResult<()> {
    match tool {
        LoadableToolSpec::Function(function) => {
            append_function_tool_if_new(
                tools,
                tool_name_map,
                None,
                &function,
                ChatToolKind::Function,
            )?;
        }
        LoadableToolSpec::Namespace(namespace) => {
            for tool in namespace.tools {
                match tool {
                    ResponsesApiNamespaceTool::Function(function) => {
                        append_function_tool_if_new(
                            tools,
                            tool_name_map,
                            Some(namespace.name.as_str()),
                            &function,
                            ChatToolKind::Function,
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn append_function_tool_if_new(
    tools: &mut Vec<Value>,
    tool_name_map: &mut ToolNameMap,
    namespace: Option<&str>,
    function: &ResponsesApiTool,
    kind: ChatToolKind,
) -> CodexResult<()> {
    if tool_name_map
        .safe_name_for(namespace, &function.name)
        .is_some()
    {
        return Ok(());
    }
    append_function_tool(tools, tool_name_map, namespace, function, kind)
}

fn events_to_response_stream(events: Vec<ResponseEvent>) -> ResponseStream {
    let (tx_event, rx_event) =
        mpsc::channel::<CodexResult<ResponseEvent>>(CHAT_COMPLETIONS_RESPONSE_CHANNEL_CAPACITY);
    let consumer_dropped = CancellationToken::new();
    let cancelled = consumer_dropped.clone();

    tokio::spawn(async move {
        for event in events {
            let send = tx_event.send(Ok(event));
            tokio::select! {
                _ = cancelled.cancelled() => return,
                result = send => {
                    if result.is_err() {
                        return;
                    }
                }
            }
        }
    });

    ResponseStream {
        rx_event,
        consumer_dropped,
    }
}

impl From<ChatUsage> for TokenUsage {
    fn from(value: ChatUsage) -> Self {
        Self {
            input_tokens: value.prompt_tokens,
            cached_input_tokens: value
                .prompt_tokens_details
                .map(|details| details.cached_tokens)
                .unwrap_or(0),
            output_tokens: value.completion_tokens,
            reasoning_output_tokens: value
                .completion_tokens_details
                .map(|details| details.reasoning_tokens)
                .unwrap_or(0),
            total_tokens: value.total_tokens,
        }
    }
}

fn append_response_item_as_chat_messages(
    messages: &mut Vec<Value>,
    item: ResponseItem,
    tool_name_map: &ToolNameMap,
) {
    match item {
        ResponseItem::Message { role, content, .. } => {
            let role = if role == "developer" { "system" } else { &role };
            messages.push(json!({
                "role": role,
                "content": content_items_to_chat_content(&content),
            }));
        }
        ResponseItem::FunctionCall {
            name,
            namespace,
            arguments,
            call_id,
            ..
        } => {
            let safe_name = tool_name_map
                .safe_name_for(namespace.as_deref(), &name)
                .map(str::to_string)
                .unwrap_or_else(|| safe_tool_name(namespace.as_deref(), &name));
            messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": safe_name,
                        "arguments": arguments,
                    }
                }],
            }));
        }
        ResponseItem::ToolSearchCall {
            call_id: Some(call_id),
            arguments,
            ..
        } => {
            let safe_name = tool_name_map
                .safe_name_for(None, "tool_search")
                .map(str::to_string)
                .unwrap_or_else(|| "tool_search".to_string());
            messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": safe_name,
                        "arguments": arguments.to_string(),
                    }
                }],
            }));
        }
        ResponseItem::FunctionCallOutput { call_id, output }
        | ResponseItem::CustomToolCallOutput {
            call_id, output, ..
        } => append_tool_output_message(messages, call_id, output),
        ResponseItem::ToolSearchOutput {
            call_id: Some(call_id),
            status,
            execution,
            tools,
        } => {
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": json!({
                    "status": status,
                    "execution": execution,
                    "tools": tools,
                }).to_string(),
            }));
        }
        ResponseItem::CustomToolCall {
            call_id,
            name,
            input,
            ..
        } => {
            let safe_name = tool_name_map
                .safe_name_for(None, &name)
                .map(str::to_string)
                .unwrap_or_else(|| safe_tool_name(None, &name));
            messages.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": safe_name,
                        "arguments": json!({ "input": input }).to_string(),
                    }
                }],
            }));
        }
        _ => {}
    }
}

fn append_tool_output_message(
    messages: &mut Vec<Value>,
    call_id: String,
    output: FunctionCallOutputPayload,
) {
    messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id,
        "content": output.to_string(),
    }));
}

fn content_items_to_chat_content(content: &[ContentItem]) -> Value {
    let text = content_items_to_text(content);
    let has_images = content
        .iter()
        .any(|item| matches!(item, ContentItem::InputImage { .. }));

    if !has_images {
        return Value::String(text);
    }

    let mut items = Vec::new();
    if !text.is_empty() {
        items.push(json!({
            "type": "text",
            "text": text,
        }));
    }
    for item in content {
        if let ContentItem::InputImage { image_url, detail } = item {
            let mut image = json!({ "url": image_url });
            if let Some(detail) = detail {
                image["detail"] = json!(detail);
            }
            items.push(json!({
                "type": "image_url",
                "image_url": image,
            }));
        }
    }

    Value::Array(items)
}

fn content_items_to_text(content: &[ContentItem]) -> String {
    content
        .iter()
        .filter_map(|item| match item {
            ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                Some(text.as_str())
            }
            ContentItem::InputImage { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn chat_content_to_text(content: Option<&Value>) -> Option<String> {
    match content? {
        Value::String(text) => Some(text.clone()),
        Value::Array(items) => {
            let text = items
                .iter()
                .filter_map(|item| item.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n");
            Some(text)
        }
        Value::Null => None,
        other => Some(other.to_string()),
    }
}

fn append_tool_as_chat_tools(
    tools: &mut Vec<Value>,
    tool_name_map: &mut ToolNameMap,
    tool: &ToolSpec,
) -> CodexResult<()> {
    match tool {
        ToolSpec::Function(function) => {
            append_function_tool(tools, tool_name_map, None, function, ChatToolKind::Function)?;
        }
        ToolSpec::Namespace(namespace) => {
            append_namespace_tools(tools, tool_name_map, namespace)?;
        }
        ToolSpec::ToolSearch {
            description,
            parameters,
            ..
        } => {
            let safe_name = unique_safe_tool_name(tool_name_map, None, "tool_search");
            tool_name_map.insert(ToolNameMapEntry {
                safe_name: safe_name.clone(),
                namespace: None,
                name: "tool_search".to_string(),
                kind: ChatToolKind::ToolSearch,
            });
            tools.push(json!({
                "type": "function",
                "function": {
                    "name": safe_name,
                    "description": description,
                    "parameters": parameters,
                }
            }));
        }
        ToolSpec::Freeform(freeform) => {
            append_freeform_tool(tools, tool_name_map, freeform);
        }
        ToolSpec::LocalShell {} => {
            append_local_shell_tool(tools, tool_name_map);
        }
        ToolSpec::ImageGeneration { .. } | ToolSpec::WebSearch { .. } => {}
    }
    Ok(())
}

fn append_namespace_tools(
    tools: &mut Vec<Value>,
    tool_name_map: &mut ToolNameMap,
    namespace: &ResponsesApiNamespace,
) -> CodexResult<()> {
    for tool in &namespace.tools {
        match tool {
            ResponsesApiNamespaceTool::Function(function) => {
                append_function_tool(
                    tools,
                    tool_name_map,
                    Some(namespace.name.as_str()),
                    function,
                    ChatToolKind::Function,
                )?;
            }
        }
    }
    Ok(())
}

fn append_function_tool(
    tools: &mut Vec<Value>,
    tool_name_map: &mut ToolNameMap,
    namespace: Option<&str>,
    function: &ResponsesApiTool,
    kind: ChatToolKind,
) -> CodexResult<()> {
    let safe_name = unique_safe_tool_name(tool_name_map, namespace, &function.name);
    tool_name_map.insert(ToolNameMapEntry {
        safe_name: safe_name.clone(),
        namespace: namespace.map(str::to_string),
        name: function.name.clone(),
        kind,
    });
    let mut chat_function = json!({
        "name": safe_name,
        "description": &function.description,
        "parameters": &function.parameters,
    });
    if function.strict {
        chat_function["strict"] = Value::Bool(true);
    }
    tools.push(json!({
        "type": "function",
        "function": chat_function,
    }));
    Ok(())
}

fn append_freeform_tool(
    tools: &mut Vec<Value>,
    tool_name_map: &mut ToolNameMap,
    freeform: &FreeformTool,
) {
    let safe_name = unique_safe_tool_name(tool_name_map, None, &freeform.name);
    tool_name_map.insert(ToolNameMapEntry {
        safe_name: safe_name.clone(),
        namespace: None,
        name: freeform.name.clone(),
        kind: ChatToolKind::Freeform,
    });
    tools.push(json!({
        "type": "function",
        "function": {
            "name": safe_name,
            "description": &freeform.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": &freeform.format.definition
                    }
                },
                "required": ["input"],
                "additionalProperties": false
            }
        }
    }));
}

fn append_local_shell_tool(tools: &mut Vec<Value>, tool_name_map: &mut ToolNameMap) {
    let safe_name = unique_safe_tool_name(tool_name_map, None, "local_shell");
    tool_name_map.insert(ToolNameMapEntry {
        safe_name: safe_name.clone(),
        namespace: None,
        name: "local_shell".to_string(),
        kind: ChatToolKind::Function,
    });
    tools.push(json!({
        "type": "function",
        "function": {
            "name": safe_name,
            "description": "Runs a local shell command through the Codex runtime.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "array",
                        "items": { "type": "string" }
                    },
                    "workdir": { "type": "string" },
                    "timeout_ms": { "type": "number" }
                },
                "required": ["command"],
                "additionalProperties": true
            }
        }
    }));
}

fn restore_tool_call(tool_call: ChatToolCall, tool_name_map: &ToolNameMap) -> ResponseItem {
    let entry = tool_name_map.get(&tool_call.function.name);
    let kind = entry
        .map(|entry| entry.kind)
        .unwrap_or(ChatToolKind::Function);
    let namespace = entry.and_then(|entry| entry.namespace.clone());
    let name = entry
        .map(|entry| entry.name.clone())
        .unwrap_or_else(|| tool_call.function.name.clone());

    match kind {
        ChatToolKind::ToolSearch => ResponseItem::ToolSearchCall {
            id: None,
            call_id: Some(tool_call.id),
            status: Some("completed".to_string()),
            execution: "client".to_string(),
            arguments: serde_json::from_str(&tool_call.function.arguments)
                .unwrap_or_else(|_| json!({})),
        },
        ChatToolKind::Freeform => ResponseItem::CustomToolCall {
            id: None,
            status: Some("completed".to_string()),
            call_id: tool_call.id,
            name,
            input: freeform_input_from_arguments(&tool_call.function.arguments),
        },
        ChatToolKind::Function => ResponseItem::FunctionCall {
            id: None,
            name,
            namespace,
            arguments: tool_call.function.arguments,
            call_id: tool_call.id,
        },
    }
}

fn freeform_input_from_arguments(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|value| {
            value
                .get("input")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| arguments.to_string())
}

fn deserialize_chat_tool_arguments<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::String(arguments) => Ok(arguments),
        Value::Null => Ok(String::new()),
        value => serde_json::to_string(&value).map_err(D::Error::custom),
    }
}

fn safe_tool_name(namespace: Option<&str>, name: &str) -> String {
    let raw = raw_tool_name(namespace, name);
    let sanitized = sanitize_tool_name(&raw);
    let needs_hash_suffix =
        sanitized != raw || sanitized.chars().count() > CHAT_COMPLETIONS_TOOL_NAME_MAX_CHARS;
    if !needs_hash_suffix {
        return sanitized;
    }

    safe_tool_name_with_hash(namespace, name)
}

fn unique_safe_tool_name(
    tool_name_map: &ToolNameMap,
    namespace: Option<&str>,
    name: &str,
) -> String {
    let safe_name = safe_tool_name(namespace, name);
    if !tool_name_map.contains_safe_name(&safe_name) {
        return safe_name;
    }

    safe_tool_name_with_hash(namespace, name)
}

fn raw_tool_name(namespace: Option<&str>, name: &str) -> String {
    match namespace {
        Some(namespace) => format!("{namespace}{name}"),
        None => name.to_string(),
    }
}

fn sanitize_tool_name(raw: &str) -> String {
    let sanitized = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect::<String>();

    if sanitized.is_empty() {
        "tool".to_string()
    } else {
        sanitized
    }
}

fn safe_tool_name_with_hash(namespace: Option<&str>, name: &str) -> String {
    let raw = raw_tool_name(namespace, name);
    let sanitized = sanitize_tool_name(&raw);
    let suffix = format!(
        "__{:016x}",
        stable_tool_name_hash(&original_tool_key(namespace, name))
    );
    let prefix_max_chars = CHAT_COMPLETIONS_TOOL_NAME_MAX_CHARS
        .saturating_sub(CHAT_COMPLETIONS_TOOL_NAME_HASH_SUFFIX_CHARS);
    let mut prefix = sanitized.chars().take(prefix_max_chars).collect::<String>();
    if prefix.is_empty() {
        prefix.push_str("tool");
    }
    format!("{prefix}{suffix}")
}

fn original_tool_key(namespace: Option<&str>, name: &str) -> String {
    match namespace {
        Some(namespace) => format!(
            "namespace:{}:{namespace}name:{}:{name}",
            namespace.len(),
            name.len()
        ),
        None => format!("function:name:{}:{name}", name.len()),
    }
}

fn stable_tool_name_hash(raw: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in raw.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
