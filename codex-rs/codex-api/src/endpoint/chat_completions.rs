use std::sync::Arc;

use crate::auth::SharedAuthProvider;
use crate::endpoint::session::EndpointSession;
use crate::error::ApiError;
use crate::provider::Provider;
use codex_client::HttpTransport;
use codex_client::RequestTelemetry;
use http::HeaderMap;
use http::Method;
use serde_json::Value;
use tracing::instrument;

pub struct ChatCompletionsClient<T: HttpTransport> {
    session: EndpointSession<T>,
}

#[derive(Default)]
pub struct ChatCompletionsOptions {
    pub extra_headers: HeaderMap,
}

impl<T: HttpTransport> ChatCompletionsClient<T> {
    pub fn new(transport: T, provider: Provider, auth: SharedAuthProvider) -> Self {
        Self {
            session: EndpointSession::new(transport, provider, auth),
        }
    }

    pub fn with_telemetry(self, request: Option<Arc<dyn RequestTelemetry>>) -> Self {
        Self {
            session: self.session.with_request_telemetry(request),
        }
    }

    #[instrument(
        name = "chat_completions.create",
        level = "info",
        skip_all,
        fields(
            transport = "chat_completions_http",
            http.method = "POST",
            api.path = "chat/completions"
        )
    )]
    pub async fn create(
        &self,
        body: Value,
        options: ChatCompletionsOptions,
    ) -> Result<Value, ApiError> {
        let response = self
            .session
            .execute(
                Method::POST,
                Self::path(),
                options.extra_headers,
                Some(body),
            )
            .await?;

        serde_json::from_slice(&response.body)
            .map_err(|err| ApiError::Stream(format!("failed to decode chat completion: {err}")))
    }

    fn path() -> &'static str {
        "chat/completions"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::AuthProvider;
    use crate::provider::RetryConfig;
    use async_trait::async_trait;
    use codex_client::Request;
    use codex_client::RequestBody;
    use codex_client::Response;
    use codex_client::StreamResponse;
    use codex_client::TransportError;
    use http::HeaderValue;
    use http::StatusCode;
    use pretty_assertions::assert_eq;
    use serde_json::json;
    use std::sync::Mutex;
    use std::time::Duration;

    #[derive(Clone, Default)]
    struct DummyTransport;

    #[async_trait]
    impl HttpTransport for DummyTransport {
        async fn execute(&self, _req: Request) -> Result<Response, TransportError> {
            Err(TransportError::Build("execute should not run".to_string()))
        }

        async fn stream(&self, _req: Request) -> Result<StreamResponse, TransportError> {
            Err(TransportError::Build("stream should not run".to_string()))
        }
    }

    #[derive(Clone, Default)]
    struct DummyAuth;

    impl AuthProvider for DummyAuth {
        fn add_auth_headers(&self, _headers: &mut HeaderMap) {}
    }

    #[derive(Clone)]
    struct CapturingTransport {
        last_request: Arc<Mutex<Option<Request>>>,
        response_body: Arc<Vec<u8>>,
    }

    impl CapturingTransport {
        fn new(response_body: Vec<u8>) -> Self {
            Self {
                last_request: Arc::new(Mutex::new(None)),
                response_body: Arc::new(response_body),
            }
        }
    }

    #[async_trait]
    impl HttpTransport for CapturingTransport {
        async fn execute(&self, req: Request) -> Result<Response, TransportError> {
            *self.last_request.lock().expect("lock request store") = Some(req);
            Ok(Response {
                status: StatusCode::OK,
                headers: HeaderMap::new(),
                body: self.response_body.as_ref().clone().into(),
            })
        }

        async fn stream(&self, _req: Request) -> Result<StreamResponse, TransportError> {
            Err(TransportError::Build("stream should not run".to_string()))
        }
    }

    fn provider(base_url: &str) -> Provider {
        Provider {
            name: "deepseek".to_string(),
            base_url: base_url.to_string(),
            query_params: None,
            headers: HeaderMap::new(),
            retry: RetryConfig {
                max_attempts: 1,
                base_delay: Duration::from_millis(1),
                retry_429: false,
                retry_5xx: true,
                retry_transport: true,
            },
            stream_idle_timeout: Duration::from_secs(1),
        }
    }

    #[test]
    fn path_is_chat_completions() {
        assert_eq!(
            ChatCompletionsClient::<DummyTransport>::path(),
            "chat/completions"
        );
    }

    #[tokio::test]
    async fn create_posts_to_provider_chat_completions_endpoint() {
        let response_body = serde_json::to_vec(&json!({
            "id": "chatcmpl-test",
            "choices": [{
                "message": {
                    "content": "ok"
                }
            }]
        }))
        .expect("serialize response");
        let transport = CapturingTransport::new(response_body);
        let client = ChatCompletionsClient::new(
            transport.clone(),
            provider("https://example.com/v1"),
            Arc::new(DummyAuth),
        );
        let mut extra_headers = HeaderMap::new();
        extra_headers.insert("x-codex-test", HeaderValue::from_static("present"));

        let response = client
            .create(
                json!({
                    "model": "deepseek-chat",
                    "messages": [{
                        "role": "user",
                        "content": "ping"
                    }],
                    "stream": false
                }),
                ChatCompletionsOptions { extra_headers },
            )
            .await
            .expect("chat completion should parse JSON response");

        assert_eq!(response["id"], "chatcmpl-test");
        let request = transport
            .last_request
            .lock()
            .expect("lock request store")
            .clone()
            .expect("request should be captured");
        assert_eq!(request.method, Method::POST);
        assert_eq!(request.url, "https://example.com/v1/chat/completions");
        assert_eq!(
            request.headers.get("x-codex-test"),
            Some(&HeaderValue::from_static("present"))
        );
        let body = request
            .body
            .as_ref()
            .and_then(RequestBody::json)
            .expect("request body should be JSON");
        assert_eq!(body["model"], "deepseek-chat");
        assert_eq!(body["messages"][0]["content"], "ping");
    }
}
