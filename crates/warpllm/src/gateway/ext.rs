//! What every protocol's conversions share: the namespaced passthrough bags and
//! two small adapters for wire values.
//!
//! Each protocol module used to carry its own `merged_ext` and `namespaced`,
//! with a note to revisit at the third copy. Google was the third. The bodies
//! differed only in which protocol they spoke, which is now an argument.

use serde_json::Value;

use crate::gateway::types::ProviderExt;
use crate::protocol::UnknownFields;
use crate::types::Protocol;

/// Flattens the ext bags relevant to rendering for `protocol`: the protocol's
/// own namespace first, overlaid by the provider's. Other providers'
/// namespaces are ignored, so a field meant for one provider never leaks into
/// another.
///
/// Another PROTOCOL's namespace is ignored too, which is a different claim and
/// is what [`Protocol::may_read`] enforces: a provider may share its name with
/// the protocol it defines, so a bag keyed `"anthropic"` can hold either
/// passthrough fields or Anthropic's own retained wire fields, and a renderer
/// for another protocol cannot tell them apart. Where the names DO match (the
/// `anthropic` provider on the Anthropic protocol) the bag is read once, and
/// the overlay is a no-op: a field addressed to "anthropic" is addressed to
/// both.
pub(crate) fn merged_ext(protocol: Protocol, ext: &ProviderExt, provider: &str) -> UnknownFields {
    let mut merged = UnknownFields::new();
    for namespace in [protocol.as_str(), provider] {
        if !protocol.may_read(namespace) {
            continue;
        }
        if let Some(Value::Object(fields)) = ext.get(namespace) {
            for (key, value) in fields {
                merged.insert(key.clone(), value.clone());
            }
        }
    }
    merged
}

/// The inverse of [`merged_ext`] for the protocol's own namespace: untyped wire
/// fields go in under this protocol's name, so a renderer for another protocol
/// knows not to emit them. An empty bag is omitted rather than stored as an
/// empty object.
pub(crate) fn namespaced(protocol: Protocol, fields: UnknownFields) -> ProviderExt {
    let mut ext = ProviderExt::new();
    if !fields.is_empty() {
        ext.insert(protocol.as_str().into(), Value::Object(fields));
    }
    ext
}

/// Wire structs are plain serde data; serialization cannot fail.
pub(crate) fn plain<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).expect("wire data serializes")
}

/// A JSON object's fields, or an empty bag for anything else.
pub(crate) fn object(value: Value) -> UnknownFields {
    match value {
        Value::Object(fields) => fields,
        _ => UnknownFields::new(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const PROTOCOLS: [Protocol; 3] = [
        Protocol::OpenAiCompat,
        Protocol::Anthropic,
        Protocol::Google,
    ];

    #[test]
    fn a_protocol_reads_its_own_bag_and_its_providers_and_nothing_else() {
        for protocol in PROTOCOLS {
            let mut ext = ProviderExt::new();
            ext.insert(
                protocol.as_str().into(),
                json!({"own": 1, "shared": "protocol"}),
            );
            ext.insert(
                "deepseek".into(),
                json!({"shared": "provider", "theirs": 2}),
            );
            ext.insert("other".into(), json!({"leak": true}));
            for other in PROTOCOLS.into_iter().filter(|other| *other != protocol) {
                ext.insert(other.as_str().into(), json!({"leak": true}));
            }
            let merged = merged_ext(protocol, &ext, "deepseek");
            assert_eq!(merged["own"], json!(1));
            assert_eq!(merged["theirs"], json!(2));
            assert_eq!(merged["shared"], json!("provider"), "the provider overlays");
            assert!(merged.get("leak").is_none(), "{}", protocol.as_str());
        }
    }

    #[test]
    fn a_provider_named_for_its_own_protocol_reads_one_bag() {
        for protocol in PROTOCOLS {
            let mut ext = ProviderExt::new();
            ext.insert(protocol.as_str().into(), json!({"x": 1}));
            assert_eq!(
                merged_ext(protocol, &ext, protocol.as_str()),
                merged_ext(protocol, &ext, "other")
            );
        }
    }

    #[test]
    fn a_provider_named_for_another_protocol_does_not_leak_its_bag() {
        for protocol in PROTOCOLS {
            for other in PROTOCOLS.into_iter().filter(|other| *other != protocol) {
                let mut ext = ProviderExt::new();
                ext.insert(other.as_str().into(), json!({"leak": true}));
                assert!(
                    merged_ext(protocol, &ext, other.as_str()).is_empty(),
                    "{} read the {} bag",
                    protocol.as_str(),
                    other.as_str()
                );
            }
        }
    }

    #[test]
    fn namespaced_files_fields_under_the_protocol_and_omits_an_empty_bag() {
        for protocol in PROTOCOLS {
            assert!(namespaced(protocol, UnknownFields::new()).is_empty());
            let filed = namespaced(protocol, object(json!({"a": 1})));
            assert_eq!(filed[protocol.as_str()], json!({"a": 1}));
        }
    }

    #[test]
    fn object_keeps_an_object_and_empties_anything_else() {
        assert_eq!(object(json!({"a": 1}))["a"], json!(1));
        for other in [json!(null), json!([1]), json!("x"), json!(7)] {
            assert!(object(other).is_empty());
        }
    }

    #[test]
    fn plain_serializes_wire_data() {
        assert_eq!(plain(&vec![1, 2]), json!([1, 2]));
    }
}
