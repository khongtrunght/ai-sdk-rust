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

/// Callback function type for handling preliminary tool results from streaming tools.
///
/// This callback is invoked when a tool produces intermediate results during streaming
/// execution. It allows real-time processing of tool results before the final output
/// is complete.
///
/// The callback receives a `ToolResultPart` containing the preliminary tool result
/// and returns a future that completes when the callback processing is done.
pub type OnPreliminaryToolResultCallback =
    Arc<dyn Fn(ToolResultPart) -> BoxFuture<'static, ()> + Send + Sync>;

/// Configuration parameters shared between text generation and streaming builders.
///
/// This structure holds all the common settings that can be applied to both
/// `GenerateTextBuilder` and `StreamTextBuilder` instances. It includes
/// parameters for model behavior, tool integration, retry policies, and
/// streaming callbacks.
#[derive(Clone)]
pub struct GenerationConfig {
    /// Tools that the language model can invoke during generation.
    ///
    /// When provided, the model can use these tools to retrieve information,
    /// perform actions, or integrate with external systems. The model must
    /// be configured to support tool use.
    pub tools: Vec<Arc<dyn Tool>>,
    /// Maximum number of sequential steps to execute.
    ///
    /// A step is a single invocation of the language model. This value controls
    /// how many times the model can be called in succession (e.g., to handle
    /// tool calls and continue generation). Defaults to 1 (single call) unless
    /// tools are provided, in which case it may need to be higher to allow
    /// multiple rounds of tool use.
    pub max_steps: u32,
    /// Sampling temperature controlling output randomness.
    ///
    /// Valid range is typically 0.0 to 2.0, with 0.0 being deterministic
    /// and higher values producing more diverse output. The exact range and
    /// default behavior depends on the underlying model provider.
    pub temperature: Option<f32>,
    /// Maximum number of tokens to generate in the output.
    ///
    /// This controls the maximum length of the model's response. If the model
    /// reaches this limit, generation will stop. The token count varies by model
    /// and tokenizer.
    pub max_tokens: Option<u32>,
    /// Policy for retrying failed API requests.
    ///
    /// Defines automatic retry behavior for transient failures such as rate limits
    /// or temporary service unavailability. Permanent errors are not retried.
    pub retry_policy: RetryPolicy,
    /// Callback for preliminary tool results from streaming tools.
    ///
    /// When a tool produces streaming output, this callback is invoked for each
    /// intermediate result as it becomes available. This is primarily used in
    /// `generate_text` when tool results stream in before the final response.
    /// The callback is not invoked for the final result.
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

/// Macro that generates the core builder pattern implementation.
///
/// This macro implements the essential builder pattern methods for a builder type.
/// It generates:
///
/// 1. **Initialization**: A `new()` constructor that creates a builder in the initial state
/// 2. **Configuration Methods**: Setters for common options (tools, max_steps, temperature, max_tokens, retry_policy)
/// 3. **State Transitions**: Methods to transition from unset to set states for model and prompt
///
/// The macro uses type-state pattern to ensure compile-time verification that
/// required fields (model and prompt) are set before building.
///
/// # Usage
///
/// The builder type must have three generic parameters:
/// - `M`: Model type (initially `()`, becomes `Arc<dyn LanguageModel>`)
/// - `P`: Prompt type (initially `()`, becomes `Vec<Message>`)
/// - `config`: Internal field to store the GenerationConfig
#[macro_export]
macro_rules! impl_builder_core {
    ($BuilderName:ident) => {
        // 1. Initial State
        impl $BuilderName<(), ()> {
            /// Creates a new builder in the initial state with default configuration.
            ///
            /// The returned builder requires both a model and prompt to be set
            /// before generation can be executed.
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
            /// Configures tools that the language model can invoke during generation.
            ///
            /// When tools are provided, the model gains the ability to call them
            /// to retrieve information, perform actions, or integrate with external systems.
            /// The model must support tool use for this to have effect.
            ///
            /// # Arguments
            ///
            /// * `tools` - A vector of tool implementations available to the model.
            pub fn tools(mut self, tools: Vec<std::sync::Arc<dyn $crate::tool::Tool>>) -> Self {
                self.config.tools = tools;
                self
            }

            /// Sets the maximum number of sequential generation steps.
            ///
            /// A step is a single invocation of the language model. This controls
            /// how many times the model will be called in succession. Useful for
            /// tool use scenarios where the model needs multiple rounds to complete
            /// a task.
            ///
            /// # Arguments
            ///
            /// * `max_steps` - The maximum number of model invocations to allow.
            pub fn max_steps(mut self, max_steps: u32) -> Self {
                self.config.max_steps = max_steps;
                self
            }

            /// Sets the sampling temperature for controlling output randomness.
            ///
            /// Temperature controls the randomness of the model's outputs. Valid
            /// ranges are typically 0.0 to 2.0, though this depends on the model.
            /// Lower values (closer to 0.0) make output more deterministic and focused,
            /// while higher values produce more diverse and creative output.
            ///
            /// # Arguments
            ///
            /// * `temperature` - The temperature value to use.
            pub fn temperature(mut self, temperature: f32) -> Self {
                self.config.temperature = Some(temperature);
                self
            }

            /// Sets the maximum number of tokens to generate in the output.
            ///
            /// This controls the maximum length of the model's response. Generation
            /// will stop when the model reaches this limit. The exact interpretation
            /// of "tokens" depends on the tokenizer used by the model provider.
            ///
            /// # Arguments
            ///
            /// * `max_tokens` - The maximum number of tokens to generate.
            pub fn max_tokens(mut self, max_tokens: u32) -> Self {
                self.config.max_tokens = Some(max_tokens);
                self
            }

            /// Sets the retry policy for handling transient API failures.
            ///
            /// The retry policy defines how the SDK should handle temporary failures
            /// such as rate limiting or service unavailability. Permanent errors
            /// are not retried regardless of policy.
            ///
            /// # Arguments
            ///
            /// * `retry_policy` - The retry policy to apply.
            pub fn retry_policy(mut self, retry_policy: $crate::retry::RetryPolicy) -> Self {
                self.config.retry_policy = retry_policy;
                self
            }
        }

        // 3. State Transition: Set Model
        impl<P> $BuilderName<(), P> {
            /// Sets the language model to use for generation.
            ///
            /// This method is required before calling `execute()` or `execute_async()`.
            /// The model is wrapped in an `Arc` to allow thread-safe shared ownership.
            ///
            /// # Arguments
            ///
            /// * `model` - An implementation of `LanguageModel` that will perform the generation.
            ///
            /// # Returns
            ///
            /// A new builder with the model configured, transitioning to a state where
            /// only a prompt is required.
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
            /// Sets the prompt from a string.
            ///
            /// This convenience method converts the string into a user message
            /// and stores it as the conversation prompt. Equivalent to calling
            /// `messages()` with a single user message.
            ///
            /// # Arguments
            ///
            /// * `prompt` - A string that will be used as the user message.
            ///
            /// # Returns
            ///
            /// A new builder with the prompt configured, transitioning to a state where
            /// the builder is ready for execution if a model has been set.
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

            /// Sets the prompt from a vector of conversation messages.
            ///
            /// This method allows providing a full conversation history, including
            /// previous user messages, assistant responses, and tool results.
            /// The messages will be sent to the model in order.
            ///
            /// # Arguments
            ///
            /// * `messages` - A vector of messages representing the conversation history.
            ///
            /// # Returns
            ///
            /// A new builder with the prompt configured, transitioning to a state where
            /// the builder is ready for execution if a model has been set.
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
