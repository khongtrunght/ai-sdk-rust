use super::prompt::Prompt;
use super::tools::{Tool, ToolChoice};
use crate::SharedProviderOptions;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration options for language model generation requests.
///
/// This struct encapsulates all available parameters for controlling language model behavior.
/// It provides fine-grained control over sampling, generation limits, response formatting,
/// and tool integration. Use this structure when making requests to language models through
/// the SDK.
///
/// # Fields
///
/// * `prompt` - The input prompt or conversation history to send to the model. This is the
///   primary content that guides the model's response generation.
///
/// * `max_output_tokens` - The maximum number of tokens the model should generate in its
///   response. Helps control response length and API costs. Typical values range from 100 to 4096.
///
/// * `temperature` - Controls randomness in token selection. Values from 0.0 to 2.0:
///   - 0.0: Deterministic, always selects the most likely token
///   - 0.7: Balanced randomness (recommended for most use cases)
///   - 2.0: Maximum randomness
///
/// * `stop_sequences` - List of strings that, when generated, will cause the model to stop
///   generating further tokens. Useful for controlling output boundaries.
///
/// * `top_p` - Nucleus sampling parameter (0.0 to 1.0). The model selects from the smallest
///   set of tokens whose probabilities sum to this value. Works well with temperature.
///
/// * `top_k` - Top-k sampling parameter. Limits selection to the k most likely next tokens,
///   reducing tail probability mass. A value of 40-50 is typical.
///
/// * `presence_penalty` - Penalty for tokens that have already appeared in the prompt
///   (-2.0 to 2.0). Positive values encourage diversity and reduce repetition.
///
/// * `frequency_penalty` - Penalty based on token frequency in the generated text (-2.0 to 2.0).
///   Positive values reduce likelihood of repeating common phrases.
///
/// * `response_format` - Specifies the desired format for the model's response, either
///   plain text or structured JSON with optional schema validation.
///
/// * `seed` - Random seed for deterministic output. When set, the same seed with the same
///   inputs will produce identical outputs (if supported by the provider).
///
/// * `tools` - Array of tool definitions available for the model to call. Enables function
///   calling and tool use capabilities.
///
/// * `tool_choice` - Strategy for tool invocation: Auto (model decides), None (disable tools),
///   Required (must call at least one), or a specific tool by name.
///
/// * `include_raw_chunks` - When streaming, includes raw provider chunks in the response
///   for debugging or advanced use cases.
///
/// * `headers` - Additional HTTP headers to include in the request. Useful for custom
///   authentication, routing, or provider-specific headers.
///
/// * `provider_options` - Provider-specific configuration options that may not be part of
///   the standard SDK parameters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CallOptions {
    /// The input prompt or conversation history for the model.
    pub prompt: Prompt,

    /// Maximum number of tokens to generate in the response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,

    /// Sampling temperature controlling randomness (0.0 to 2.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Sequences that trigger generation to stop when encountered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,

    /// Nucleus sampling probability mass (0.0 to 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Top-k sampling parameter limiting token selection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,

    /// Penalty for tokens that have appeared in the prompt (-2.0 to 2.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Penalty based on token frequency in generated text (-2.0 to 2.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// Expected format for the model's response (Text or JSON).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,

    /// Random seed for deterministic generation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    /// Tool definitions available for the model to call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,

    /// Strategy for tool selection and invocation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// Whether to include raw provider chunks in streaming responses.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_raw_chunks: Option<bool>,

    /// Additional HTTP headers for the provider request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headers: Option<HashMap<String, String>>,

    /// Provider-specific configuration options.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_options: Option<SharedProviderOptions>,
}

/// Specifies the expected format for the language model's response.
///
/// The response format controls how the model should structure its output. This can be used
/// to enforce specific output formats like JSON for structured data extraction or validation.
///
/// # Variants
///
/// * `Text` - Plain text format. The model generates natural language text without structural
///   constraints. This is the default and most flexible format.
///
/// * `Json` - Structured JSON format. The model generates output in valid JSON format. You can
///   optionally provide a JSON schema to guide the structure.
///   - `schema`: JSON Schema (as serde_json::Value) defining the expected structure
///   - `name`: Optional name/identifier for the schema
///   - `description`: Optional description of what the JSON should contain
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ResponseFormat {
    /// Plain text format without structural constraints.
    ///
    /// The model generates natural language text freely. This is the default and most
    /// flexible format, suitable for general-purpose text generation.
    Text,
    /// Structured JSON format with optional schema validation.
    ///
    /// The model generates output in valid JSON format. You can optionally provide a
    /// JSON schema to guide the structure, a name to identify the schema, and a
    /// description of what the JSON should contain.
    Json {
        /// JSON Schema defining the expected structure of the output
        #[serde(skip_serializing_if = "Option::is_none")]
        schema: Option<serde_json::Value>,
        /// Optional name or identifier for the schema
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// Optional description of what the JSON should contain
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::language_model::prompt::Message;

    #[test]
    fn test_call_options() {
        let opts = CallOptions {
            prompt: vec![Message::System {
                content: "test".into(),
            }]
            .into(),
            temperature: Some(0.7),
            max_output_tokens: Some(1000),
            ..Default::default()
        };
        let json = serde_json::to_string(&opts).unwrap();
        assert!(json.contains("temperature"));
        assert!(json.contains("maxOutputTokens"));
    }

    #[test]
    fn test_response_format_text() {
        let format = ResponseFormat::Text;
        let json = serde_json::to_value(&format).unwrap();
        assert_eq!(json["type"], "text");
    }

    #[test]
    fn test_response_format_json() {
        let format = ResponseFormat::Json {
            schema: None,
            name: Some("MySchema".into()),
            description: None,
        };
        let json = serde_json::to_value(&format).unwrap();
        assert_eq!(json["type"], "json");
        assert_eq!(json["name"], "MySchema");
    }
}
