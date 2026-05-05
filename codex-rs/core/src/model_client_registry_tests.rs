use crate::model_client_registry::ModelClientRegistry;
use codex_model_provider_info::ModelProviderInfo;
use codex_protocol::ThreadId;
use codex_protocol::config_types::Verbosity;
use codex_protocol::protocol::SessionSource;

fn provider(name: &str) -> ModelProviderInfo {
    ModelProviderInfo {
        name: name.to_string(),
        base_url: Some(format!("http://127.0.0.1/{name}/v1")),
        requires_openai_auth: false,
        ..Default::default()
    }
}

#[test]
fn registry_reuses_client_for_same_provider_id() {
    let registry = ModelClientRegistry::new(
        /*auth_manager*/ None,
        ThreadId::new(),
        "install-test".to_string(),
        SessionSource::Exec,
        Some(Verbosity::Low),
        /*enable_request_compression*/ false,
        /*include_timing_metrics*/ false,
        /*beta_features_header*/ None,
    );

    let first = registry.client_for_provider("first", provider("first"));
    let second = registry.client_for_provider("first", provider("first"));

    assert!(first.ptr_eq(&second));
}

#[test]
fn registry_creates_distinct_clients_for_distinct_provider_ids() {
    let registry = ModelClientRegistry::new(
        /*auth_manager*/ None,
        ThreadId::new(),
        "install-test".to_string(),
        SessionSource::Exec,
        None,
        /*enable_request_compression*/ false,
        /*include_timing_metrics*/ false,
        /*beta_features_header*/ None,
    );

    let first = registry.client_for_provider("first", provider("first"));
    let second = registry.client_for_provider("second", provider("second"));

    assert!(!first.ptr_eq(&second));
}
