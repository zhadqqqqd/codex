use crate::inference_broker::FallbackPolicy;
use crate::inference_broker::InferenceBroker;
use crate::inference_broker::InferenceBrokerError;
use crate::inference_broker::InferenceCandidate;
use crate::inference_broker::InferencePurpose;
use crate::inference_broker::ProviderIdentity;

#[test]
fn active_provider_only_rejects_native_openai_fallback_for_non_native_turn() {
    let active_provider = ProviderIdentity::non_native("deepseek");
    let candidate = InferenceCandidate {
        provider: ProviderIdentity::native_openai("openai"),
        model: "gpt-5.4-mini".to_string(),
    };

    let err = InferenceBroker::resolve_route(
        InferencePurpose::FileOcr,
        &active_provider,
        candidate,
        FallbackPolicy::ActiveProviderOnly,
        false,
    )
    .expect_err("native fallback should be rejected");

    assert_eq!(
        err,
        InferenceBrokerError::ActiveProviderOnlyViolation {
            active_provider_id: "deepseek".to_string(),
            requested_provider_id: "openai".to_string(),
        }
    );
}

#[test]
fn same_provider_auxiliary_model_is_not_fallback() {
    let active_provider = ProviderIdentity::non_native("deepseek");
    let candidate = InferenceCandidate {
        provider: ProviderIdentity::non_native("deepseek"),
        model: "deepseek-vision".to_string(),
    };

    let route = InferenceBroker::resolve_route(
        InferencePurpose::ImageUnderstanding,
        &active_provider,
        candidate,
        FallbackPolicy::ActiveProviderOnly,
        false,
    )
    .expect("same provider routing should be allowed");

    assert_eq!(route.provider_id, "deepseek");
    assert_eq!(route.model, "deepseek-vision");
    assert_eq!(route.billed_to_provider_id, "deepseek");
    assert!(!route.fallback_used);
    assert!(!route.user_approved);
}

#[test]
fn cross_provider_route_requires_explicit_approval() {
    let active_provider = ProviderIdentity::non_native("deepseek");
    let candidate = InferenceCandidate {
        provider: ProviderIdentity::native_openai("openai"),
        model: "gpt-5.4-mini".to_string(),
    };

    let err = InferenceBroker::resolve_route(
        InferencePurpose::DocumentExtraction,
        &active_provider,
        candidate.clone(),
        FallbackPolicy::SameProviderThenAsk,
        false,
    )
    .expect_err("fallback without approval should fail");

    assert_eq!(
        err,
        InferenceBrokerError::FallbackRequiresApproval {
            active_provider_id: "deepseek".to_string(),
            requested_provider_id: "openai".to_string(),
        }
    );

    let approved = InferenceBroker::resolve_route(
        InferencePurpose::DocumentExtraction,
        &active_provider,
        candidate,
        FallbackPolicy::SameProviderThenAsk,
        true,
    )
    .expect("approved fallback should resolve");

    assert_eq!(approved.provider_id, "openai");
    assert_eq!(approved.billed_to_provider_id, "openai");
    assert!(approved.fallback_used);
    assert!(approved.user_approved);
}
