use crate::retry::RetryPolicy;
use crate::tool::Tool;
use ai_sdk_provider::{
    language_model::{AssistantContentPart, TextPart, ToolResultPart},
    Content, Usage,
};
use futures::future::BoxFuture;
use std::sync::Arc;

pub mod generate;
pub mod stream;

pub use generate::{generate_text, GenerateTextBuilder, GenerateTextResult, StepResult};
pub use stream::{stream_text, StreamTextBuilder, StreamTextResult, TextStreamPart};

/// Callback type for preliminary tool results (streaming tools)
pub type OnPreliminaryToolResultCallback =
    Arc<dyn Fn(ToolResultPart) -> BoxFuture<'static, ()> + Send + Sync>;

/// Holds configuration parameters common to both streaming and non-streaming builders.
#[derive(Clone)]
pub struct GenerationConfig {
    /// List of tools available to the model.
    pub tools: Vec<Arc<dyn Tool>>,
    /// Maximum number of steps (sequential LLM calls) to execute.
    /// Defaults to 1 (single call) unless tools are provided, where it might need more.
    pub max_steps: u32,
    /// Sampling temperature (0.0 to 1.0 or higher depending on model).
    /// Higher values make output more random.
    pub temperature: Option<f32>,
    /// Maximum number of tokens to generate in the output.
    pub max_tokens: Option<u32>,
    /// Policy for retrying failed requests.
    pub retry_policy: RetryPolicy,
    /// Callback for preliminary tool results (streaming tools).
    /// Primarily used in `generate_text` when tool results stream in before the final response.
    pub on_preliminary_tool_result: Option<OnPreliminaryToolResultCallback>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            max_steps: 1,
            temperature: None,
            max_tokens: None,
            retry_policy: RetryPolicy::default(),
            on_preliminary_tool_result: None,
        }
    }
}

/// Macro to implement the common builder pattern (New, Setters, Transitions).
#[macro_export]
macro_rules! impl_builder_core {
    ($BuilderName:ident) => {
        // 1. Initial State
        impl $BuilderName<(), ()> {
            /// Create a new builder in the initial state
            pub fn new() -> Self {
                Self {
                    model: (),
                    prompt: (),
                    config: $crate::text::GenerationConfig::default(),
                }
            }
        }

        impl Default for $BuilderName<(), ()> {
            fn default() -> Self {
                Self::new()
            }
        }

        // 2. Configuration Setters (Available in ANY state)
        impl<M, P> $BuilderName<M, P> {
            /// Add tools that the model can call
            pub fn tools(mut self, tools: Vec<std::sync::Arc<dyn $crate::tool::Tool>>) -> Self {
                self.config.tools = tools;
                self
            }

            /// Set maximum number of steps (tool call rounds)
            pub fn max_steps(mut self, max_steps: u32) -> Self {
                self.config.max_steps = max_steps;
                self
            }

            /// Set temperature (0.0 to 2.0)
            pub fn temperature(mut self, temperature: f32) -> Self {
                self.config.temperature = Some(temperature);
                self
            }

            /// Set maximum tokens to generate
            pub fn max_tokens(mut self, max_tokens: u32) -> Self {
                self.config.max_tokens = Some(max_tokens);
                self
            }

            /// Set retry policy
            pub fn retry_policy(mut self, retry_policy: $crate::retry::RetryPolicy) -> Self {
                self.config.retry_policy = retry_policy;
                self
            }
        }

        // 3. State Transition: Set Model
        impl<P> $BuilderName<(), P> {
            /// Set the language model
            pub fn model<Mod: ai_sdk_provider::language_model::LanguageModel + 'static>(
                self,
                model: Mod,
            ) -> $BuilderName<std::sync::Arc<dyn ai_sdk_provider::language_model::LanguageModel>, P>
            {
                $BuilderName {
                    model: std::sync::Arc::new(model),
                    prompt: self.prompt,
                    config: self.config,
                }
            }
        }

        // 4. State Transition: Set Prompt
        impl<M> $BuilderName<M, ()> {
            /// Set the prompt from a string
            pub fn prompt(
                self,
                prompt: impl Into<String>,
            ) -> $BuilderName<M, Vec<ai_sdk_provider::language_model::Message>> {
                let text = prompt.into();
                let messages = vec![ai_sdk_provider::language_model::Message::User {
                    content: vec![ai_sdk_provider::language_model::UserContentPart::Text { text }],
                }];

                $BuilderName {
                    model: self.model,
                    prompt: messages,
                    config: self.config,
                }
            }

            /// Set the prompt from messages
            pub fn messages(
                self,
                messages: Vec<ai_sdk_provider::language_model::Message>,
            ) -> $BuilderName<M, Vec<ai_sdk_provider::language_model::Message>> {
                $BuilderName {
                    model: self.model,
                    prompt: messages,
                    config: self.config,
                }
            }
        }
    };
}

fn accumulate_usage(total: &mut Usage, new: &Usage) {
    if let (Some(t), Some(n)) = (total.input_tokens, new.input_tokens) {
        total.input_tokens = Some(t + n);
    }
    if let (Some(t), Some(n)) = (total.output_tokens, new.output_tokens) {
        total.output_tokens = Some(t + n);
    }
    if let (Some(t), Some(n)) = (total.total_tokens, new.total_tokens) {
        total.total_tokens = Some(t + n);
    }
}

fn convert_content(c: Content) -> AssistantContentPart {
    match c {
        Content::Text(x) => AssistantContentPart::Text(x),
        Content::ToolCall(x) => AssistantContentPart::ToolCall(x),
        Content::Reasoning(x) => AssistantContentPart::Reasoning(x),
        Content::File(x) => AssistantContentPart::File(x),
        Content::ToolResult(x) => AssistantContentPart::ToolResult(x),
        Content::Source(_) => AssistantContentPart::Text(TextPart {
            text: String::new(),
            provider_metadata: None,
        }),
    }
}
