use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use codex_login::AuthManager;
use codex_model_provider_info::ModelProviderInfo;
use codex_protocol::ThreadId;
use codex_protocol::config_types::Verbosity;
use codex_protocol::protocol::SessionSource;

use crate::client::ModelClient;

#[derive(Debug)]
pub(crate) struct ModelClientRegistry {
    auth_manager: Option<Arc<AuthManager>>,
    conversation_id: ThreadId,
    installation_id: String,
    session_source: SessionSource,
    model_verbosity: Option<Verbosity>,
    enable_request_compression: bool,
    include_timing_metrics: bool,
    beta_features_header: Option<String>,
    window_generation: AtomicU64,
    clients: Mutex<HashMap<String, ModelClient>>,
}

impl ModelClientRegistry {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        auth_manager: Option<Arc<AuthManager>>,
        conversation_id: ThreadId,
        installation_id: String,
        session_source: SessionSource,
        model_verbosity: Option<Verbosity>,
        enable_request_compression: bool,
        include_timing_metrics: bool,
        beta_features_header: Option<String>,
    ) -> Self {
        Self {
            auth_manager,
            conversation_id,
            installation_id,
            session_source,
            model_verbosity,
            enable_request_compression,
            include_timing_metrics,
            beta_features_header,
            window_generation: AtomicU64::new(0),
            clients: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn client_for_provider(
        &self,
        provider_id: impl Into<String>,
        provider_info: ModelProviderInfo,
    ) -> ModelClient {
        let provider_id = provider_id.into();
        let mut clients = self
            .clients
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        clients
            .entry(provider_id)
            .or_insert_with(|| {
                let client = ModelClient::new(
                    self.auth_manager.clone(),
                    self.conversation_id,
                    self.installation_id.clone(),
                    provider_info,
                    self.session_source.clone(),
                    self.model_verbosity,
                    self.enable_request_compression,
                    self.include_timing_metrics,
                    self.beta_features_header.clone(),
                );
                client.set_window_generation(self.window_generation.load(Ordering::Relaxed));
                client
            })
            .clone()
    }

    pub(crate) fn set_window_generation(&self, window_generation: u64) {
        self.window_generation
            .store(window_generation, Ordering::Relaxed);
        let clients = self
            .clients
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for client in clients.values() {
            client.set_window_generation(window_generation);
        }
    }

    pub(crate) fn advance_window_generation(&self) {
        let next = self.window_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let clients = self
            .clients
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for client in clients.values() {
            client.set_window_generation(next);
        }
    }
}
