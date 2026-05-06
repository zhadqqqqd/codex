#![allow(dead_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InferencePurpose {
    MainTurn,
    FileOcr,
    ImageUnderstanding,
    DocumentExtraction,
    WebSearchSynthesis,
    ToolSearchRanking,
    SkillDependencyResolution,
    McpToolAssistedInference,
    MemorySummarization,
    ContextCompaction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FallbackPolicy {
    ActiveProviderOnly,
    SameProviderThenAsk,
    ExplicitModelOnly,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProviderKind {
    NativeOpenAi,
    NonNative,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProviderIdentity {
    pub(crate) id: String,
    pub(crate) kind: ProviderKind,
}

impl ProviderIdentity {
    pub(crate) fn non_native(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: ProviderKind::NonNative,
        }
    }

    pub(crate) fn native_openai(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: ProviderKind::NativeOpenAi,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InferenceCandidate {
    pub(crate) provider: ProviderIdentity,
    pub(crate) model: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InferenceRoute {
    pub(crate) purpose: InferencePurpose,
    pub(crate) provider_id: String,
    pub(crate) model: String,
    pub(crate) billed_to_provider_id: String,
    pub(crate) fallback_used: bool,
    pub(crate) user_approved: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InferenceBrokerError {
    Disabled,
    ActiveProviderOnlyViolation {
        active_provider_id: String,
        requested_provider_id: String,
    },
    FallbackRequiresApproval {
        active_provider_id: String,
        requested_provider_id: String,
    },
}

pub(crate) struct InferenceBroker;

impl InferenceBroker {
    pub(crate) fn resolve_route(
        purpose: InferencePurpose,
        active_provider: &ProviderIdentity,
        candidate: InferenceCandidate,
        policy: FallbackPolicy,
        user_approved_cross_provider: bool,
    ) -> Result<InferenceRoute, InferenceBrokerError> {
        if policy == FallbackPolicy::Disabled {
            return Err(InferenceBrokerError::Disabled);
        }

        let same_provider = candidate.provider.id == active_provider.id;
        if same_provider {
            return Ok(InferenceRoute {
                purpose,
                provider_id: candidate.provider.id.clone(),
                model: candidate.model,
                billed_to_provider_id: active_provider.id.clone(),
                fallback_used: false,
                user_approved: false,
            });
        }

        if policy == FallbackPolicy::ActiveProviderOnly {
            return Err(InferenceBrokerError::ActiveProviderOnlyViolation {
                active_provider_id: active_provider.id.clone(),
                requested_provider_id: candidate.provider.id,
            });
        }

        if !user_approved_cross_provider {
            return Err(InferenceBrokerError::FallbackRequiresApproval {
                active_provider_id: active_provider.id.clone(),
                requested_provider_id: candidate.provider.id,
            });
        }

        Ok(InferenceRoute {
            purpose,
            provider_id: candidate.provider.id.clone(),
            model: candidate.model,
            billed_to_provider_id: candidate.provider.id,
            fallback_used: true,
            user_approved: true,
        })
    }
}
