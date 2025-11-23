use super::*;
use crate::SharedProviderMetadata;
use serde::{Deserialize, Serialize};

/// A single event or chunk in a streaming language model response.
///
/// When streaming is enabled, the model's response is delivered as a sequence of
/// StreamPart events rather than a complete response. Each event represents a portion
/// of the response content, metadata, or lifecycle information. This enables processing
/// and displaying the response incrementally as it's generated.
///
/// # Stream Lifecycle
///
/// A typical streaming sequence follows this pattern:
/// 1. `StreamStart` - Initial event with warnings
/// 2. Text/Reasoning/ToolInput/etc events (multiple) - Content being generated
/// 3. `ResponseMetadata` - Provider metadata about the response
/// 4. `Finish` - Stream completion with usage information
///
/// # Content Events
///
/// Content is streamed with three events per part:
/// - `*Start` - Beginning of the content part (provides the ID)
/// - `*Delta` - Incremental chunks of the content
/// - `*End` - End of the content part
///
/// # Error Handling
///
/// Errors can occur at any point and are signaled with the `Error` event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum StreamPart {
    // Text streaming events
    /// Marks the beginning of a text content part and provides its ID.
    TextStart {
        /// Unique identifier used to correlate deltas and end events
        id: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },
    /// Incremental text content being streamed.
    ///
    /// This event contains a chunk of text that should be appended to the current
    /// text part's accumulated content.
    TextDelta {
        /// Identifier of the text part this delta belongs to
        id: String,
        /// A chunk of text content
        delta: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },
    /// Marks the end of a text content part.
    TextEnd {
        /// Identifier of the text part being completed
        id: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },

    // Reasoning streaming events
    /// Marks the beginning of a reasoning content part.
    ///
    /// Some models expose their internal reasoning process. This event marks the
    /// start of that reasoning content.
    ReasoningStart {
        /// Unique identifier for this reasoning part
        id: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },
    /// Incremental reasoning content being streamed.
    ReasoningDelta {
        /// Identifier of the reasoning part this delta belongs to
        id: String,
        /// A chunk of reasoning content
        delta: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },
    /// Marks the end of a reasoning content part.
    ReasoningEnd {
        /// Identifier of the reasoning part being completed
        id: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },

    // Tool input streaming events
    /// Marks the beginning of a tool call's input/arguments.
    ///
    /// This event indicates the model is beginning to generate arguments for a
    /// tool invocation. The arguments will be streamed as a JSON string via ToolInputDelta.
    #[serde(rename_all = "camelCase")]
    ToolInputStart {
        /// Unique identifier for this tool input
        id: String,
        /// Name of the tool being called
        tool_name: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
        /// Whether the provider will handle execution of this tool
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        /// Whether this is a dynamically generated tool call
        #[serde(skip_serializing_if = "Option::is_none")]
        dynamic: Option<bool>,
        /// Optional display title for the tool call
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    /// Incremental tool input arguments being streamed.
    ///
    /// The delta contains JSON string fragments that should be concatenated to
    /// build the complete arguments JSON.
    ToolInputDelta {
        /// Identifier of the tool input part this delta belongs to
        id: String,
        /// A fragment of the tool arguments JSON
        delta: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },
    /// Marks the end of a tool input part.
    ToolInputEnd {
        /// Identifier of the tool input part being completed
        id: String,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },

    // Complete tool call and result (not streamed)
    /// A complete tool call part (not streamed incrementally).
    ToolCall(ToolCallPart),
    /// A complete tool result part.
    ToolResult(ToolResultPart),

    // Files and sources
    /// File or media content generated by the model.
    File(FilePart),
    /// A source citation referenced by the model.
    Source(SourcePart),

    // Stream lifecycle events
    /// Initial event signaling the start of a stream.
    ///
    /// This is always the first event in a stream and contains any warnings
    /// that occurred during call initialization.
    StreamStart {
        /// Any warnings about the call or stream
        warnings: Vec<CallWarning>,
    },
    /// Response metadata from the provider.
    ///
    /// Contains information about token usage, model details, and other provider
    /// metadata for the response.
    ResponseMetadata {
        /// Metadata about the response
        #[serde(flatten)]
        metadata: ResponseMetadata,
    },
    /// Final event indicating the stream has completed.
    ///
    /// This is the last event in a successful stream and contains usage information
    /// and the reason generation stopped.
    #[serde(rename_all = "camelCase")]
    Finish {
        /// Token usage statistics for the request
        usage: Usage,
        /// Reason why generation stopped (e.g., "stop", "max_tokens")
        finish_reason: FinishReason,
        /// Optional provider-specific metadata
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_metadata: Option<SharedProviderMetadata>,
    },

    // Raw and error events
    /// Raw provider response chunk (for debugging/advanced use).
    ///
    /// When `include_raw_chunks` is enabled in CallOptions, raw provider chunks
    /// are included in the stream for inspection and debugging.
    #[serde(rename_all = "camelCase")]
    Raw {
        /// The raw value from the provider's response
        raw_value: serde_json::Value,
    },
    /// Error event indicating a problem during streaming.
    ///
    /// Errors can occur at any point in the stream. This event contains the
    /// error message. The stream may continue or terminate depending on the error.
    Error {
        /// Description of the error that occurred
        error: String,
    },
}

/// A warning message about a language model call.
///
/// Warnings indicate non-fatal issues or noteworthy conditions that occurred during
/// the call. Unlike errors, warnings do not prevent the call from completing, but
/// they provide useful information about potential issues or limitations that occurred.
///
/// Warnings are typically included in the `StreamStart` event at the beginning of a stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallWarning {
    /// The warning message describing what occurred
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_part_text_delta() {
        let part = StreamPart::TextDelta {
            id: "0".into(),
            delta: "Hello".into(),
            provider_metadata: None,
        };
        let json = serde_json::to_value(&part).unwrap();
        assert_eq!(json["type"], "text-delta");
        assert_eq!(json["delta"], "Hello");
    }

    #[test]
    fn test_stream_part_finish() {
        let part = StreamPart::Finish {
            usage: Usage::default(),
            finish_reason: FinishReason::Stop,
            provider_metadata: None,
        };
        let json = serde_json::to_value(&part).unwrap();
        assert_eq!(json["type"], "finish");
        assert_eq!(json["finishReason"], "stop");
    }

    #[test]
    fn test_stream_part_tool_input_start() {
        let part = StreamPart::ToolInputStart {
            id: "tool-1".into(),
            tool_name: "search".into(),
            provider_metadata: None,
            provider_executed: None,
            dynamic: Some(true),
            title: None,
        };
        let json = serde_json::to_value(&part).unwrap();
        assert_eq!(json["type"], "tool-input-start");
        assert_eq!(json["toolName"], "search");
        assert_eq!(json["dynamic"], true);
    }
}
