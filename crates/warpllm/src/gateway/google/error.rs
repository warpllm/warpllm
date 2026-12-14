//! What a Google failure MEANS: an error envelope in, warpllm's canonical
//! failure form out.
//!
//! One direction only, like [`anthropic`](crate::gateway::anthropic::error):
//! nothing answers in this protocol, so there is nothing to render.
//!
//! # Where the signals are
//!
//! The envelope is `{"error": {"code": <http status>, "message": …, "status":
//! "RESOURCE_EXHAUSTED", "details": […]}}`. The numeric `code` repeats the HTTP
//! status and the string `status` names the failure's FAMILY, so it plays the
//! part Anthropic's `type` does.
//!
//! The per-failure code is in `details`, in two places:
//!
//! * a `google.rpc.ErrorInfo` carries a `reason`. A bad API key is HTTP 400
//!   `INVALID_ARGUMENT` with the reason `API_KEY_INVALID`, so the family alone
//!   would tell the caller to fix their request when it is their key.
//! * a `google.rpc.QuotaFailure` names the quota that ran out in
//!   `violations[].quotaId`, such as `GenerateRequestsPerDayPerProjectPerModel-
//!   FreeTier`, which is what separates a daily quota from a per-minute limit
//!   without reading the message.
//!
//! Both are Google's own identifiers and are read as `provider_code`, which is
//! why [`ErrorMapper::from_code`] is implemented here as well as
//! [`ErrorMapper::from_status_and_type`]. A quota id wins over an `ErrorInfo`
//! reason when both are present, because it is the more specific of the two.
//!
//! The status arms come before the family arms, which is Anthropic's order and
//! for its reason: a family only decides a failure whose status said nothing,
//! such as a mid-stream error event that arrives after a 200.
//!
//! The family names are the ones in Google's error reference, checked
//! 2026-12-08: <https://ai.google.dev/gemini-api/docs/generate-content/api-errors>.

use std::time::Duration;

use serde_json::Value;

use crate::error::Error;
use crate::gateway::error::{Classified, Envelope, ErrorMapper, MatchesProtocol, envelope_error};

/// Parses a Google error body, falling back to the raw text when it is not one.
///
/// `retry_after` comes from the response headers when there is one. Google
/// usually puts the delay in the BODY instead (`RetryInfo.retryDelay`, such as
/// `"23s"`), so that is the fallback. The body carries no request id, so the
/// one passed in is the only one there is.
// Dead until the transport (subtask 6 of #35) calls it.
#[allow(dead_code)]
pub(crate) fn error_from_body(
    provider: &'static str,
    status: u16,
    body: &str,
    retry_after: Option<Duration>,
    request_id: Option<String>,
) -> Error {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let error = parsed.as_ref().map(|value| &value["error"]);
    let field = |name: &str| {
        error
            .and_then(|error| error[name].as_str())
            .map(str::to_string)
    };
    envelope_error(
        provider,
        status,
        body,
        &MatchesProtocol,
        &Google,
        Envelope {
            error_type: field("status"),
            code: quota_id(error).or_else(|| error_reason(error)),
            message: field("message"),
            request_id,
            retry_after: retry_after.or_else(|| retry_delay(error)),
        },
    )
}

/// The first `details` entry of one `@type`, such as `google.rpc.RetryInfo`.
fn detail<'a>(error: Option<&'a Value>, kind: &str) -> Option<&'a Value> {
    error?["details"].as_array()?.iter().find(|entry| {
        entry["@type"]
            .as_str()
            .is_some_and(|name| name.ends_with(kind))
    })
}

/// `ErrorInfo.reason`: Google's code for this particular failure.
fn error_reason(error: Option<&Value>) -> Option<String> {
    detail(error, "google.rpc.ErrorInfo")?["reason"]
        .as_str()
        .map(str::to_string)
}

/// The quota that ran out. A daily quota is preferred when several violations
/// are listed, since it is the one waiting does not fix.
fn quota_id(error: Option<&Value>) -> Option<String> {
    let ids: Vec<&str> = detail(error, "google.rpc.QuotaFailure")?["violations"]
        .as_array()?
        .iter()
        .filter_map(|violation| violation["quotaId"].as_str())
        .collect();
    ids.iter()
        .copied()
        .find(|id| id.contains("PerDay"))
        .or_else(|| ids.first().copied())
        .map(str::to_string)
}

/// `RetryInfo.retryDelay`, a protobuf duration such as `"23s"` or `"23.5s"`.
fn retry_delay(error: Option<&Value>) -> Option<Duration> {
    let text = detail(error, "google.rpc.RetryInfo")?["retryDelay"].as_str()?;
    let seconds: f64 = text.strip_suffix('s')?.parse().ok()?;
    Duration::try_from_secs_f64(seconds).ok()
}

/// The error vocabulary every Google backend shares. Deliberately does not read
/// `message`, for the reason the Anthropic mapper gives. A quota id is a code,
/// not free text.
struct Google;

impl ErrorMapper for Google {
    /// A failure's own code, the strongest signal there is.
    ///
    /// **`API_KEY_INVALID`** is [`Error::Authentication`]. Google sends it as a
    /// 400 `INVALID_ARGUMENT`, which the family would read as a malformed
    /// request.
    ///
    /// **A quota id containing `PerDay`** is [`Error::QuotaExceeded`]: a spent
    /// daily quota is not fixed by waiting a few seconds, and Google's
    /// `retryDelay` is reported to be misleading for one. A per-minute quota
    /// stays a rate limit.
    ///
    /// Other `ErrorInfo` reasons are left unmapped until each is checked
    /// against Google's documentation.
    fn from_code(&self, code: &str) -> Option<Classified> {
        Some(match code {
            "API_KEY_INVALID" => Error::Authentication,
            code if code.contains("PerDay") => Error::QuotaExceeded,
            _ => return None,
        })
    }

    /// **429 is [`Error::RateLimited`]** unless the quota id above says a daily
    /// quota ran out, which `from_code` has already decided by now.
    ///
    /// **503 is [`Error::Overloaded`]**, documented as the service being
    /// temporarily overloaded or down.
    ///
    /// **404 is [`Error::ModelNotFound`]** because a model is the only resource
    /// a reachable request asks Google to find. An expired cache would answer
    /// with the same status and family, so the renderer refuses a
    /// `cachedContent` reference, and
    /// `request::tests::a_cached_content_reference_cannot_reach_google` pins it
    /// so this comment cannot quietly become false.
    ///
    /// **`FAILED_PRECONDITION` is [`Error::PermissionDenied`].** On the Gemini
    /// API it means things like the free tier not being available in the
    /// caller's country. Changing the request cannot fix that, which is what
    /// `InvalidRequest` would tell them to do.
    ///
    /// **400, 500 and 504 mostly fall through** to `classify`'s residual, which
    /// already reads them.
    fn from_status_and_type(&self, status: u16, error_type: Option<&str>) -> Option<Classified> {
        Some(match (status, error_type) {
            (401, _) => Error::Authentication,
            (403, _) => Error::PermissionDenied,
            (404, _) => Error::ModelNotFound,
            (429, _) => Error::RateLimited,
            (503, _) => Error::Overloaded,

            (_, Some("PERMISSION_DENIED" | "FAILED_PRECONDITION")) => Error::PermissionDenied,
            (_, Some("NOT_FOUND")) => Error::ModelNotFound,
            (_, Some("RESOURCE_EXHAUSTED")) => Error::RateLimited,
            (_, Some("UNAVAILABLE")) => Error::Overloaded,
            // A timeout Google reported is an unattributed server fault, not
            // `StreamStalled`, which is warpllm reporting that IT stopped waiting.
            (_, Some("INTERNAL" | "DEADLINE_EXCEEDED")) => Error::ServerError,
            (_, Some("INVALID_ARGUMENT")) => Error::InvalidRequest,
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn envelope(status: &str, message: &str) -> String {
        json!({"error": {"code": 0, "message": message, "status": status}}).to_string()
    }

    fn error(status: u16, body: &str) -> Error {
        error_from_body("google", status, body, None, None)
    }

    /// Shaped like Google's documented invalid-key response.
    fn invalid_key() -> String {
        json!({"error": {
            "code": 400,
            "message": "API key not valid. Please pass a valid API key.",
            "status": "INVALID_ARGUMENT",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": "API_KEY_INVALID",
                "domain": "googleapis.com"
            }]
        }})
        .to_string()
    }

    fn quota(quota_id: &str) -> String {
        json!({"error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaMetric": "m", "quotaId": quota_id}]
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "23s"}
            ]
        }})
        .to_string()
    }

    #[test]
    fn statuses_decide_first() {
        let body = envelope("INVALID_ARGUMENT", "x");
        // A status outranks a family that disagrees with it.
        assert!(matches!(error(429, &body), Error::RateLimited(_)));
        assert!(matches!(
            error(401, &envelope("", "x")),
            Error::Authentication(_)
        ));
        assert!(matches!(
            error(403, &envelope("", "x")),
            Error::PermissionDenied(_)
        ));
        assert!(matches!(
            error(404, &envelope("", "x")),
            Error::ModelNotFound(_)
        ));
        assert!(matches!(
            error(503, &envelope("", "x")),
            Error::Overloaded(_)
        ));
    }

    #[test]
    fn a_family_decides_when_the_status_says_nothing() {
        // A mid-stream error event arrives after a 200.
        for (family, check) in [
            (
                "PERMISSION_DENIED",
                (|e: &Error| matches!(e, Error::PermissionDenied(_))) as fn(&Error) -> bool,
            ),
            ("FAILED_PRECONDITION", |e| {
                matches!(e, Error::PermissionDenied(_))
            }),
            ("NOT_FOUND", |e| matches!(e, Error::ModelNotFound(_))),
            ("RESOURCE_EXHAUSTED", |e| matches!(e, Error::RateLimited(_))),
            ("UNAVAILABLE", |e| matches!(e, Error::Overloaded(_))),
            ("INTERNAL", |e| matches!(e, Error::ServerError(_))),
            ("DEADLINE_EXCEEDED", |e| matches!(e, Error::ServerError(_))),
            ("INVALID_ARGUMENT", |e| {
                matches!(e, Error::InvalidRequest(_))
            }),
        ] {
            assert!(check(&error(200, &envelope(family, "x"))), "{family}");
        }
    }

    #[test]
    fn plain_statuses_fall_through_to_the_residual() {
        assert!(matches!(
            error(400, &envelope("", "x")),
            Error::InvalidRequest(_)
        ));
        assert!(matches!(
            error(500, &envelope("", "x")),
            Error::ServerError(_)
        ));
    }

    #[test]
    fn a_body_that_is_not_an_envelope_still_classifies_by_status() {
        assert!(matches!(
            error(429, "<html>slow down</html>"),
            Error::RateLimited(_)
        ));
    }

    /// The documented bad-key response is the user's key, not their request.
    #[test]
    fn a_bad_api_key_is_an_authentication_failure_not_an_invalid_request() {
        let Error::Authentication(details) = error(400, &invalid_key()) else {
            panic!("a bad API key was not reported as an authentication failure");
        };
        assert_eq!(details.provider_code.as_deref(), Some("API_KEY_INVALID"));
        assert_eq!(details.error_type.as_deref(), Some("INVALID_ARGUMENT"));
    }

    #[test]
    fn a_spent_daily_quota_is_quota_exceeded_and_a_per_minute_one_is_a_rate_limit() {
        let daily = quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier");
        let Error::QuotaExceeded(details) = error(429, &daily) else {
            panic!("a daily quota was not QuotaExceeded");
        };
        assert_eq!(
            details.provider_code.as_deref(),
            Some("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        );
        assert!(matches!(
            error(
                429,
                &quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier")
            ),
            Error::RateLimited(_)
        ));
        // No details at all stays a rate limit.
        assert!(matches!(
            error(429, &envelope("RESOURCE_EXHAUSTED", "x")),
            Error::RateLimited(_)
        ));
    }

    #[test]
    fn a_daily_quota_wins_when_several_are_listed() {
        let body = json!({"error": {"status": "RESOURCE_EXHAUSTED", "details": [{
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": "PerMinuteThing"}, {"quotaId": "PerDayThing"}]
        }]}})
        .to_string();
        assert!(matches!(error(429, &body), Error::QuotaExceeded(_)));
    }

    #[test]
    fn the_retry_delay_comes_from_the_body_and_a_header_still_wins() {
        let body = quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier");
        let Error::RateLimited(from_body) = error_from_body("google", 429, &body, None, None)
        else {
            panic!("expected a rate limit");
        };
        assert_eq!(from_body.retry_after, Some(Duration::from_secs(23)));
        let Error::RateLimited(from_header) =
            error_from_body("google", 429, &body, Some(Duration::from_secs(5)), None)
        else {
            panic!("expected a rate limit");
        };
        assert_eq!(from_header.retry_after, Some(Duration::from_secs(5)));
    }

    #[test]
    fn retry_delays_parse_whole_and_fractional_seconds_and_reject_nonsense() {
        let delay = |text: &str| {
            let body = json!({"error": {"details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": text
            }]}});
            retry_delay(Some(&body["error"]))
        };
        assert_eq!(delay("23s"), Some(Duration::from_secs(23)));
        assert_eq!(delay("23.5s"), Some(Duration::from_millis(23_500)));
        for bad in ["", "23", "soon", "-4s", "s"] {
            assert_eq!(delay(bad), None, "{bad}");
        }
    }
}
