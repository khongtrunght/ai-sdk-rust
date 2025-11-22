use crate::error::GenerateError;
use crate::retry::RetryPolicy;
use crate::tool::{Tool, ToolExecutor};
use crate::Result;
use ai_sdk_provider::language_model::{
    AssistantContentPart, CallOptions, Content, FinishReason, LanguageModel, Message, TextPart,
    Tool as ProviderTool, ToolCallPart, ToolChoice, ToolResultPart, Usage, UserContentPart,
};
use futures::future::BoxFuture;
use std::future::IntoFuture;
use std::sync::Arc;

/// Callback type for preliminary tool results (streaming tools)
pub type OnPreliminaryToolResultCallback =
    Arc<dyn Fn(ToolResultPart) -> BoxFuture<'static, ()> + Send + Sync>;

struct GenerationConfig {
    tools: Vec<Arc<dyn Tool>>,
    max_steps: u32,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    retry_policy: RetryPolicy,
    on_preliminary_tool_result: Option<OnPreliminaryToolResultCallback>,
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

/// Builder for text generation with strict state validation.
///
/// - `M`: Represents the Model state (`()` or `Arc<dyn LanguageModel>`)
/// - `P`: Represents the Prompt state (`()` or `Vec<Message>`)
pub struct GenerateTextBuilder<M, P> {
    model: M,
    prompt: P,
    config: GenerationConfig,
}

impl GenerateTextBuilder<(), ()> {
    /// Creates a new GenerateTextBuilder with default settings.
    pub fn new() -> Self {
        Self {
            model: (),
            prompt: (),
            config: GenerationConfig::default(),
        }
    }
}

impl<M, P> GenerateTextBuilder<M, P> {
    /// Add tools that the model can call
    pub fn tools(mut self, tools: Vec<Arc<dyn Tool>>) -> Self {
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
    pub fn retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    /// Set callback for preliminary tool results (streaming tools)
    pub fn on_preliminary_tool_result(mut self, callback: OnPreliminaryToolResultCallback) -> Self {
        self.config.on_preliminary_tool_result = Some(callback);
        self
    }
}

impl<P> GenerateTextBuilder<(), P> {
    /// Set the language model to use
    pub fn model<M: LanguageModel + 'static>(
        self,
        model: M,
    ) -> GenerateTextBuilder<Arc<dyn LanguageModel>, P> {
        GenerateTextBuilder {
            model: Arc::new(model),
            prompt: self.prompt,
            config: self.config,
        }
    }
}

impl<M> GenerateTextBuilder<M, ()> {
    /// Set the prompt from a string
    pub fn prompt(self, prompt: impl Into<String>) -> GenerateTextBuilder<M, Vec<Message>> {
        let text = prompt.into();
        let messages = vec![Message::User {
            content: vec![UserContentPart::Text { text }],
        }];

        GenerateTextBuilder {
            model: self.model,
            prompt: messages,
            config: self.config,
        }
    }

    /// Set the prompt from messages
    pub fn messages(self, messages: Vec<Message>) -> GenerateTextBuilder<M, Vec<Message>> {
        GenerateTextBuilder {
            model: self.model,
            prompt: messages,
            config: self.config,
        }
    }
}

impl GenerateTextBuilder<Arc<dyn LanguageModel>, Vec<Message>> {
    /// Execute the text generation.
    ///
    /// This method is only available when both `.model()` and `.prompt()`/`.messages()`
    /// have been called.
    pub async fn execute(self) -> Result<GenerateTextResult> {
        // No unwrapping needed - types guarantee existence
        let model = self.model;
        let mut messages = self.prompt;

        // Deconstruct config
        let GenerationConfig {
            tools,
            max_steps,
            temperature,
            max_tokens,
            retry_policy,
            on_preliminary_tool_result,
        } = self.config;

        let tool_executor = ToolExecutor::new(tools);
        let mut steps = Vec::new();
        let mut total_usage = Usage {
            input_tokens: Some(0),
            output_tokens: Some(0),
            total_tokens: Some(0),
            reasoning_tokens: None,
            cached_input_tokens: None,
        };

        for step_index in 0..max_steps {
            // Prepare call options
            let mut options = CallOptions {
                prompt: messages.clone().into(),
                temperature,
                max_output_tokens: max_tokens,
                ..Default::default()
            };

            // Add tools if available
            if !tool_executor.tools().is_empty() {
                let tool_defs = tool_executor.tool_definitions();
                options.tools = Some(tool_defs.into_iter().map(ProviderTool::Function).collect());
                options.tool_choice = Some(ToolChoice::Auto);
            }

            // Call model with retry
            let response = retry_policy
                .retry(|| {
                    let model = model.clone();
                    let options = options.clone();
                    async move { model.do_generate(options).await }
                })
                .await
                .map_err(GenerateError::ProviderError)?;

            // Track usage
            if let (Some(total_input), Some(input)) =
                (total_usage.input_tokens, response.usage.input_tokens)
            {
                total_usage.input_tokens = Some(total_input + input);
            }
            if let (Some(total_output), Some(output)) =
                (total_usage.output_tokens, response.usage.output_tokens)
            {
                total_usage.output_tokens = Some(total_output + output);
            }
            if let (Some(total), Some(step_total)) =
                (total_usage.total_tokens, response.usage.total_tokens)
            {
                total_usage.total_tokens = Some(total + step_total);
            }

            // Extract tool calls
            let tool_calls = extract_tool_calls(&response.content);

            // Store step result
            let step_result = StepResult {
                step_index,
                response_content: response.content.clone(),
                tool_calls: tool_calls.clone(),
                finish_reason: response.finish_reason,
                usage: response.usage.clone(),
            };
            steps.push(step_result);

            // Check if we should continue
            if tool_calls.is_empty() || response.finish_reason != FinishReason::ToolCalls {
                break;
            }

            // Execute tools
            let tool_results = if let Some(ref callback) = on_preliminary_tool_result {
                // Execute with streaming support
                let mut results = Vec::new();
                for tool_call in tool_calls {
                    let callback = callback.clone();
                    let result = tool_executor
                        .execute_tool_with_stream(tool_call, move |preliminary| {
                            let cb = callback.clone();
                            let preliminary = preliminary.clone();
                            // Spawn async callback
                            tokio::spawn(async move {
                                cb(preliminary).await;
                            });
                        })
                        .await;
                    results.push(result);
                }
                results
            } else {
                // Standard non-streaming execution
                tool_executor.execute_tools(tool_calls).await
            };

            // Append assistant message with tool calls
            messages.push(Message::Assistant {
                content: response
                    .content
                    .into_iter()
                    .map(|c| match c {
                        Content::Text(tp) => AssistantContentPart::Text(tp),
                        Content::ToolCall(tc) => AssistantContentPart::ToolCall(tc),
                        Content::Reasoning(rp) => AssistantContentPart::Reasoning(rp),
                        Content::File(fp) => AssistantContentPart::File(fp),
                        Content::ToolResult(tr) => AssistantContentPart::ToolResult(tr),
                        Content::Source(_) => {
                            // Source is not an AssistantContentPart, skip it
                            AssistantContentPart::Text(TextPart {
                                text: String::new(),
                                provider_metadata: None,
                            })
                        }
                    })
                    .collect(),
            });

            // Append tool results
            messages.push(Message::Tool {
                content: tool_results,
            });
        }

        Ok(GenerateTextResult { steps, total_usage })
    }
}

impl IntoFuture for GenerateTextBuilder<Arc<dyn LanguageModel>, Vec<Message>> {
    type Output = Result<GenerateTextResult>;
    // We use BoxFuture because naming the specific future type of an async fn is difficult
    type IntoFuture = BoxFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        // Box::pin allows us to wrap the async execution into a concrete type
        Box::pin(self.execute())
    }
}

impl Default for GenerateTextBuilder<(), ()> {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of text generation
pub struct GenerateTextResult {
    steps: Vec<StepResult>,
    total_usage: Usage,
}

impl GenerateTextResult {
    /// Create a new GenerateTextResult
    pub(crate) fn new(steps: Vec<StepResult>, total_usage: Usage) -> Self {
        Self { steps, total_usage }
    }
}

impl GenerateTextResult {
    /// Get the final text response
    pub fn text(&self) -> String {
        self.steps
            .last()
            .map(|step| extract_text(&step.response_content))
            .unwrap_or_default()
    }

    /// Get all steps
    pub fn steps(&self) -> &[StepResult] {
        &self.steps
    }

    /// Get total token usage across all steps
    pub fn usage(&self) -> &Usage {
        &self.total_usage
    }

    /// Get finish reason from the last step
    pub fn finish_reason(&self) -> &FinishReason {
        self.steps
            .last()
            .map(|s| &s.finish_reason)
            .unwrap_or(&FinishReason::Stop)
    }
}

/// Result of a single generation step
#[derive(Debug, Clone)]
pub struct StepResult {
    /// Index of this step in the generation sequence
    pub step_index: u32,
    /// Content returned by the model in this step
    pub response_content: Vec<Content>,
    /// Tool calls made by the model in this step
    pub tool_calls: Vec<ToolCallPart>,
    /// Reason why generation finished
    pub finish_reason: FinishReason,
    /// Token usage for this step
    pub usage: Usage,
}

/// Entry point function
pub fn generate_text() -> GenerateTextBuilder<(), ()> {
    GenerateTextBuilder::new()
}
// Helper functions
fn extract_tool_calls(content: &[Content]) -> Vec<ToolCallPart> {
    content
        .iter()
        .filter_map(|c| match c {
            Content::ToolCall(tc) => Some(tc.clone()),
            _ => None,
        })
        .collect()
}

fn extract_text(content: &[Content]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            Content::Text(text_part) => Some(text_part.text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_tool_calls() {
        let content = vec![
            Content::Text(TextPart {
                text: "Hello".to_string(),
                provider_metadata: None,
            }),
            Content::ToolCall(ToolCallPart {
                tool_call_id: "call_123".to_string(),
                tool_name: "weather".to_string(),
                input: r#"{"location":"Tokyo"}"#.to_string(),
                provider_executed: None,
                dynamic: None,
                provider_metadata: None,
            }),
        ];

        let tool_calls = extract_tool_calls(&content);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].tool_name, "weather");
    }

    #[test]
    fn test_extract_text() {
        let content = vec![
            Content::Text(TextPart {
                text: "Hello".to_string(),
                provider_metadata: None,
            }),
            Content::Text(TextPart {
                text: " world".to_string(),
                provider_metadata: None,
            }),
        ];

        let text = extract_text(&content);
        assert_eq!(text, "Hello world");
    }

    #[test]
    fn test_builder_defaults() {
        let builder = GenerateTextBuilder::new();
        assert_eq!(builder.config.max_steps, 1);
        assert!(builder.config.temperature.is_none());
        assert!(builder.config.max_tokens.is_none());
    }
}
