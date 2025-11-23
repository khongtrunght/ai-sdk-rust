//! # AI SDK Provider Utilities
//!
//! Common utility functions for implementing AI SDK providers.
//!
//! This crate provides shared functionality for provider implementations,
//! including HTTP header management, request/response handling, and other
//! cross-cutting concerns. These utilities promote code reuse and consistency
//! across different provider implementations.

#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

use std::collections::HashMap;

/// Merges base headers with optional override headers.
///
/// This function combines default headers (typically from provider configuration) with
/// user-supplied headers from the request. Override headers take precedence when keys
/// conflict. The base map is consumed to avoid unnecessary allocations.
///
/// # Arguments
///
/// * `base` - Default headers from provider configuration (consumed)
/// * `overrides` - Optional request-specific headers that override base headers
///
/// # Returns
///
/// A merged header map with override values taking precedence over base values
pub fn merge_headers(
    mut base: HashMap<String, String>,
    overrides: Option<&HashMap<String, String>>,
) -> HashMap<String, String> {
    if let Some(headers) = overrides {
        // Extend the base map. If keys exist in both, the 'overrides' value overwrites the 'base' value.
        base.extend(headers.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    base
}

/// Merges headers and converts to reqwest HeaderMap.
///
/// Convenience function that merges base and override headers, then converts the
/// result to a `reqwest::header::HeaderMap` suitable for direct use with reqwest
/// HTTP clients. Invalid header names or values are silently dropped.
///
/// # Arguments
///
/// * `base` - Default headers from provider configuration (consumed)
/// * `overrides` - Optional request-specific headers that override base headers
///
/// # Returns
///
/// A `reqwest::header::HeaderMap` ready for use with reqwest HTTP requests
///
/// # Example
///
/// ```rust,ignore
/// use ai_sdk_provider_utils::merge_headers_reqwest;
/// use std::collections::HashMap;
///
/// let mut base_headers = HashMap::new();
/// base_headers.insert("Authorization".to_string(), "Bearer token".to_string());
///
/// let mut custom_headers = HashMap::new();
/// custom_headers.insert("X-Custom-Header".to_string(), "value".to_string());
///
/// let headers = merge_headers_reqwest(base_headers, Some(&custom_headers));
///
/// let response = reqwest::Client::new()
///     .post("https://api.example.com/generate")
///     .headers(headers)
///     .json(&request_body)
///     .send()
///     .await?;
/// ```
#[cfg(feature = "reqwest")]
pub fn merge_headers_reqwest(
    base: HashMap<String, String>,
    overrides: Option<&HashMap<String, String>>,
) -> reqwest::header::HeaderMap {
    let merged = merge_headers(base, overrides);
    let mut header_map = reqwest::header::HeaderMap::new();

    for (key, value) in merged {
        if let (Ok(name), Ok(val)) = (
            reqwest::header::HeaderName::from_bytes(key.as_bytes()),
            reqwest::header::HeaderValue::from_str(&value),
        ) {
            header_map.insert(name, val);
        }
    }

    header_map
}

#[cfg(test)]
mod tests {
    #[test]
    fn it_works() {
        assert_eq!(2 + 2, 4);
    }
}
