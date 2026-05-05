use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::info;
use tracing::warn;

use crate::client::ModelClientSession;
use crate::session::INITIAL_SUBMIT_ID;
use crate::session::session::Session;
use crate::session::turn::build_prompt;
use crate::session::turn::built_tools;
use codex_otel::STARTUP_PREWARM_AGE_AT_FIRST_TURN_METRIC;
use codex_otel::STARTUP_PREWARM_DURATION_METRIC;
use codex_otel::SessionTelemetry;
use codex_protocol::error::CodexErr;
use codex_protocol::error::Result as CodexResult;
use codex_protocol::models::BaseInstructions;

pub(crate) struct SessionStartupPrewarmHandle {
    provider_id: String,
    task: JoinHandle<CodexResult<PreparedStartupPrewarm>>,
    started_at: Instant,
    timeout: Duration,
}

pub(crate) struct PreparedStartupPrewarm {
    provider_id: String,
    client_session: ModelClientSession,
}

impl PreparedStartupPrewarm {
    pub(crate) fn new(provider_id: String, client_session: ModelClientSession) -> Self {
        Self {
            provider_id,
            client_session,
        }
    }
}

pub(crate) enum SessionStartupPrewarmResolution {
    Cancelled,
    Ready {
        provider_id: String,
        client_session: Box<ModelClientSession>,
    },
    Unavailable {
        status: &'static str,
        prewarm_duration: Option<Duration>,
    },
}

impl SessionStartupPrewarmHandle {
    pub(crate) fn new(
        provider_id: String,
        task: JoinHandle<CodexResult<PreparedStartupPrewarm>>,
        started_at: Instant,
        timeout: Duration,
    ) -> Self {
        Self {
            provider_id,
            task,
            started_at,
            timeout,
        }
    }

    async fn resolve(
        self,
        session_telemetry: &SessionTelemetry,
        cancellation_token: &CancellationToken,
        current_provider_id: &str,
    ) -> SessionStartupPrewarmResolution {
        let Self {
            provider_id,
            mut task,
            started_at,
            timeout,
        } = self;
        let age_at_first_turn = started_at.elapsed();
        let remaining = timeout.saturating_sub(age_at_first_turn);

        if provider_id != current_provider_id {
            task.abort();
            session_telemetry.record_duration(
                STARTUP_PREWARM_AGE_AT_FIRST_TURN_METRIC,
                age_at_first_turn,
                &[("status", "provider_mismatch")],
            );
            info!(
                prewarm_provider_id = %provider_id,
                turn_provider_id = %current_provider_id,
                "discarding startup websocket prewarm for different provider"
            );
            return SessionStartupPrewarmResolution::Unavailable {
                status: "provider_mismatch",
                prewarm_duration: None,
            };
        }

        let resolution = if task.is_finished() {
            Self::resolution_from_join_result(task.await, started_at)
        } else {
            match tokio::select! {
                _ = cancellation_token.cancelled() => None,
                result = tokio::time::timeout(remaining, &mut task) => Some(result),
            } {
                Some(Ok(result)) => Self::resolution_from_join_result(result, started_at),
                Some(Err(_elapsed)) => {
                    task.abort();
                    info!("startup websocket prewarm timed out before the first turn could use it");
                    SessionStartupPrewarmResolution::Unavailable {
                        status: "timed_out",
                        prewarm_duration: Some(started_at.elapsed()),
                    }
                }
                None => {
                    task.abort();
                    session_telemetry.record_duration(
                        STARTUP_PREWARM_AGE_AT_FIRST_TURN_METRIC,
                        age_at_first_turn,
                        &[("status", "cancelled")],
                    );
                    session_telemetry.record_duration(
                        STARTUP_PREWARM_DURATION_METRIC,
                        started_at.elapsed(),
                        &[("status", "cancelled")],
                    );
                    return SessionStartupPrewarmResolution::Cancelled;
                }
            }
        };

        match resolution {
            SessionStartupPrewarmResolution::Cancelled => {
                SessionStartupPrewarmResolution::Cancelled
            }
            SessionStartupPrewarmResolution::Ready {
                provider_id,
                client_session,
            } if provider_id == current_provider_id => {
                session_telemetry.record_duration(
                    STARTUP_PREWARM_AGE_AT_FIRST_TURN_METRIC,
                    age_at_first_turn,
                    &[("status", "consumed")],
                );
                SessionStartupPrewarmResolution::Ready {
                    provider_id,
                    client_session,
                }
            }
            SessionStartupPrewarmResolution::Ready { provider_id, .. } => {
                session_telemetry.record_duration(
                    STARTUP_PREWARM_AGE_AT_FIRST_TURN_METRIC,
                    age_at_first_turn,
                    &[("status", "provider_mismatch")],
                );
                info!(
                    prewarm_provider_id = %provider_id,
                    turn_provider_id = %current_provider_id,
                    "discarding startup websocket prewarm for different provider"
                );
                SessionStartupPrewarmResolution::Unavailable {
                    status: "provider_mismatch",
                    prewarm_duration: None,
                }
            }
            SessionStartupPrewarmResolution::Unavailable {
                status,
                prewarm_duration,
            } => {
                session_telemetry.record_duration(
                    STARTUP_PREWARM_AGE_AT_FIRST_TURN_METRIC,
                    age_at_first_turn,
                    &[("status", status)],
                );
                if let Some(prewarm_duration) = prewarm_duration {
                    session_telemetry.record_duration(
                        STARTUP_PREWARM_DURATION_METRIC,
                        prewarm_duration,
                        &[("status", status)],
                    );
                }
                SessionStartupPrewarmResolution::Unavailable {
                    status,
                    prewarm_duration,
                }
            }
        }
    }

    fn resolution_from_join_result(
        result: std::result::Result<CodexResult<PreparedStartupPrewarm>, tokio::task::JoinError>,
        started_at: Instant,
    ) -> SessionStartupPrewarmResolution {
        match result {
            Ok(Ok(prewarmed_session)) => SessionStartupPrewarmResolution::Ready {
                provider_id: prewarmed_session.provider_id,
                client_session: Box::new(prewarmed_session.client_session),
            },
            Ok(Err(err)) => {
                warn!("startup websocket prewarm setup failed: {err:#}");
                SessionStartupPrewarmResolution::Unavailable {
                    status: "failed",
                    prewarm_duration: None,
                }
            }
            Err(err) => {
                warn!("startup websocket prewarm setup join failed: {err}");
                SessionStartupPrewarmResolution::Unavailable {
                    status: "join_failed",
                    prewarm_duration: Some(started_at.elapsed()),
                }
            }
        }
    }
}

impl Session {
    pub(crate) async fn schedule_startup_prewarm(self: &Arc<Self>, base_instructions: String) {
        let session_telemetry = self.services.session_telemetry.clone();
        let (provider_id, provider) = self.provider_id_and_provider().await;
        let websocket_connect_timeout = provider.websocket_connect_timeout();
        let started_at = Instant::now();
        let startup_prewarm_session = Arc::clone(self);
        let startup_prewarm_provider_id = provider_id.clone();
        let startup_prewarm = tokio::spawn(async move {
            let result = schedule_startup_prewarm_inner(
                startup_prewarm_session,
                base_instructions,
                startup_prewarm_provider_id,
            )
            .await;
            let status = if result.is_ok() { "ready" } else { "failed" };
            session_telemetry.record_duration(
                STARTUP_PREWARM_DURATION_METRIC,
                started_at.elapsed(),
                &[("status", status)],
            );
            result
        });
        self.set_session_startup_prewarm(SessionStartupPrewarmHandle::new(
            provider_id,
            startup_prewarm,
            started_at,
            websocket_connect_timeout,
        ))
        .await;
    }

    pub(crate) async fn consume_startup_prewarm_for_regular_turn(
        &self,
        cancellation_token: &CancellationToken,
        current_provider_id: &str,
    ) -> SessionStartupPrewarmResolution {
        let Some(startup_prewarm) = self.take_session_startup_prewarm().await else {
            return SessionStartupPrewarmResolution::Unavailable {
                status: "not_scheduled",
                prewarm_duration: None,
            };
        };
        startup_prewarm
            .resolve(
                &self.services.session_telemetry,
                cancellation_token,
                current_provider_id,
            )
            .await
    }
}

async fn schedule_startup_prewarm_inner(
    session: Arc<Session>,
    base_instructions: String,
    scheduled_provider_id: String,
) -> CodexResult<PreparedStartupPrewarm> {
    let startup_turn_context = session
        .new_default_turn_with_sub_id(INITIAL_SUBMIT_ID.to_owned())
        .await;
    let startup_provider_id = startup_turn_context.config.model_provider_id.clone();
    if startup_provider_id != scheduled_provider_id {
        return Err(CodexErr::InvalidRequest(format!(
            "startup prewarm provider changed before setup: scheduled `{scheduled_provider_id}`, got `{startup_provider_id}`"
        )));
    }

    let startup_cancellation_token = CancellationToken::new();
    let startup_router = built_tools(
        session.as_ref(),
        startup_turn_context.as_ref(),
        &[],
        &HashSet::new(),
        /*skills_outcome*/ None,
        &startup_cancellation_token,
    )
    .await?;
    let startup_prompt = build_prompt(
        Vec::new(),
        startup_router.as_ref(),
        startup_turn_context.as_ref(),
        BaseInstructions {
            text: base_instructions,
        },
    );
    let startup_turn_metadata_header = startup_turn_context
        .turn_metadata_state
        .current_header_value();
    let model_client = session.services.model_clients.client_for_provider(
        startup_turn_context.config.model_provider_id.clone(),
        startup_turn_context.config.model_provider.clone(),
    );
    let mut client_session = model_client.new_session();
    client_session
        .prewarm_websocket(
            &startup_prompt,
            &startup_turn_context.model_info,
            &startup_turn_context.session_telemetry,
            startup_turn_context.reasoning_effort,
            startup_turn_context.reasoning_summary,
            startup_turn_context.config.service_tier,
            startup_turn_metadata_header.as_deref(),
        )
        .await?;

    Ok(PreparedStartupPrewarm::new(
        startup_provider_id,
        client_session,
    ))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use codex_model_provider_info::ModelProviderInfo;
    use codex_protocol::ThreadId;
    use codex_protocol::protocol::SessionSource;

    use super::*;

    #[test]
    fn prewarm_resolution_uses_provider_id_from_prepared_session() {
        let resolution = SessionStartupPrewarmHandle::resolution_from_join_result(
            Ok(Ok(PreparedStartupPrewarm {
                provider_id: "actual-provider".to_string(),
                client_session: test_model_client_session(),
            })),
            Instant::now(),
        );

        match resolution {
            SessionStartupPrewarmResolution::Ready { provider_id, .. } => {
                assert_eq!(provider_id, "actual-provider");
            }
            SessionStartupPrewarmResolution::Cancelled
            | SessionStartupPrewarmResolution::Unavailable { .. } => {
                panic!("expected ready prewarm resolution");
            }
        }
    }

    fn test_model_client_session() -> ModelClientSession {
        crate::client::ModelClient::new(
            /*auth_manager*/ None,
            ThreadId::try_from("00000000-0000-4000-8000-000000000001")
                .expect("test thread id should be valid"),
            /*installation_id*/ "11111111-1111-4111-8111-111111111111".to_string(),
            ModelProviderInfo::create_openai_provider(/* base_url */ /*base_url*/ None),
            SessionSource::Exec,
            /*model_verbosity*/ None,
            /*enable_request_compression*/ false,
            /*include_timing_metrics*/ false,
            /*beta_features_header*/ None,
        )
        .new_session()
    }
}
