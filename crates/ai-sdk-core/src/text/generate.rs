use super::{GenerationConfig, OnPreliminaryToolResultCallback};
use crate::error::GenerateError;
use crate::impl_builder_core;
use crate::text::{accumulate_usage, convert_content};
use crate::tool::ToolExecutor;
use crate::Result;
use ai_sdk_provider::language_model::{
    Content, FinishReason, LanguageModel, Message, Tool as ProviderTool, ToolCallPart, ToolChoice,
    ToolResultPart, Usage,
};
use futures::future::BoxFuture;
use std::future::IntoFuture;
use std::sync::Arc;

// -----------------------------------------------------------------------------
// Builder Definition
// -----------------------------------------------------------------------------

/// Builder for text generation.
///
/// This builder allows configuring the model, prompt, tools, and other settings
/// before executing the generation.
pub struct GenerateTextBuilder<M, P> {
    model: M,
    prompt: P,
    config: GenerationConfig,
}

// Use the macro to implement new(), setters, and transitions
impl_builder_core!(GenerateTextBuilder);

// Implement methods specific to this builder
impl<M, P> GenerateTextBuilder<M, P> {
    /// Set a callback for preliminary tool results.
    ///
    /// This is useful when you want to receive updates about tool execution
    /// (e.g., partial outputs from long-running tools) while the tool is still running,
    /// even in a non-streaming generation context.
    pub fn on_preliminary_tool_result(mut self, callback: OnPreliminaryToolResultCallback) -> Self {
        self.config.on_preliminary_tool_result = Some(callback);
        self
    }
}

// -----------------------------------------------------------------------------
// Execution Logic
// -----------------------------------------------------------------------------

impl GenerateTextBuilder<Arc<dyn LanguageModel>, Vec<Message>> {
    /// Execute the text generation.
    ///
    /// This will send the prompt to the model, handle tool calls if tools are provided,
    /// and return the final result.
    ///
    /// # Returns
    /// A `Result` containing `GenerateTextResult` on success, or a `GenerateError` on failure.
    pub async fn execute(self) -> Result<GenerateTextResult> {
        let model = self.model;
        let mut messages = self.prompt;

        // Unpack config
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
            let mut builder = model.generate(messages.clone());

            if let Some(temperature) = temperature {
                builder = builder.temperature(temperature);
            }
            if let Some(max_tokens) = max_tokens {
                builder = builder.max_tokens(max_tokens);
            }

            if !tool_executor.tools().is_empty() {
                let tool_defs = tool_executor.tool_definitions();
                builder = builder
                    .tools(tool_defs.into_iter().map(ProviderTool::Function).collect())
                    .tool_choice(ToolChoice::Auto);
            }

            // Retry policy
            let response = retry_policy
                .retry(|| {
                    let builder = builder.clone();
                    async move { builder.await }
                })
                .await
                .map_err(GenerateError::ProviderError)?;

            // Track usage
            accumulate_usage(&mut total_usage, &response.usage);

            let tool_calls = extract_tool_calls(&response.content);

            // Execute tools if any
            let mut tool_results = Vec::new();
            if !tool_calls.is_empty() && response.finish_reason == FinishReason::ToolCalls {
                if let Some(ref callback) = on_preliminary_tool_result {
                    for tool_call in &tool_calls {
                        let callback = callback.clone();
                        let result = tool_executor
                            .execute_tool_with_stream(tool_call.clone(), move |preliminary| {
                                let cb = callback.clone();
                                let preliminary = preliminary.clone();
                                tokio::spawn(async move {
                                    cb(preliminary).await;
                                });
                            })
                            .await;
                        tool_results.push(result);
                    }
                } else {
                    tool_results = tool_executor.execute_tools(tool_calls.clone()).await;
                };
            }

            steps.push(StepResult {
                step_index,
                response_content: response.content.clone(),
                tool_calls: tool_calls.clone(),
                tool_results: tool_results.clone(),
                finish_reason: response.finish_reason,
                usage: response.usage.clone(),
            });

            if tool_calls.is_empty() || response.finish_reason != FinishReason::ToolCalls {
                break;
            }

            // Update history
            messages.push(Message::Assistant {
                content: response.content.into_iter().map(convert_content).collect(),
            });
            messages.push(Message::Tool {
                content: tool_results,
            });
        }

        Ok(GenerateTextResult { steps, total_usage })
    }
}

// -----------------------------------------------------------------------------
// IntoFuture
// -----------------------------------------------------------------------------

impl IntoFuture for GenerateTextBuilder<Arc<dyn LanguageModel>, Vec<Message>> {
    type Output = Result<GenerateTextResult>;
    type IntoFuture = BoxFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.execute())
    }
}

// -----------------------------------------------------------------------------
// Helper Structs & Functions
// -----------------------------------------------------------------------------

/// Result of a text generation call.
pub struct GenerateTextResult {
    /// The sequence of steps executed during the generation.
    /// Each step represents a single call to the language model.
    steps: Vec<StepResult>,
    /// The total token usage across all steps.
    total_usage: Usage,
}

impl GenerateTextResult {
    /// Returns the generated text from the last step.
    ///
    /// If the last step produced multiple text parts, they are concatenated.
    pub fn text(&self) -> String {
        self.steps
            .last()
            .map(|step| extract_text(&step.response_content))
            .unwrap_or_default()
    }

    /// Returns the tool calls from the last step.
    pub fn tool_calls(&self) -> &[ToolCallPart] {
        self.steps
            .last()
            .map(|step| step.tool_calls.as_slice())
            .unwrap_or_default()
    }

    /// Returns the tool results from the last step.
    pub fn tool_results(&self) -> &[ToolResultPart] {
        self.steps
            .last()
            .map(|step| step.tool_results.as_slice())
            .unwrap_or_default()
    }

    /// Returns the list of steps executed.
    pub fn steps(&self) -> &[StepResult] {
        &self.steps
    }

    /// Returns the total usage across all steps.
    pub fn usage(&self) -> &Usage {
        &self.total_usage
    }

    /// Returns the finish reason of the last step.
    pub fn finish_reason(&self) -> &FinishReason {
        self.steps
            .last()
            .map(|s| &s.finish_reason)
            .unwrap_or(&FinishReason::Stop)
    }
}

/// Result of a single step in the generation process.
#[derive(Debug, Clone)]
pub struct StepResult {
    /// The index of this step (0-based).
    pub step_index: u32,
    /// The content returned by the model in this step.
    pub response_content: Vec<Content>,
    /// The tool calls generated in this step.
    pub tool_calls: Vec<ToolCallPart>,
    /// The tool results produced in this step (executed after the model response).
    pub tool_results: Vec<ToolResultPart>,
    /// The reason why the model stopped generating in this step.
    pub finish_reason: FinishReason,
    /// The token usage for this step.
    pub usage: Usage,
}

/// Generates text using a language model.
///
/// This function creates a builder that allows you to configure the model, prompt,
/// tools, and other parameters.
///
/// # Example
///
/// ```rust,ignore
/// use ai_sdk_core::generate_text;
/// use ai_sdk_openai::openai;
///
/// let result = generate_text()
///     .model(openai("gpt-4"))
///     .prompt("Hello, world!")
///     .execute()
///     .await?;
///
/// println!("{}", result.text());
/// ```
pub fn generate_text() -> GenerateTextBuilder<(), ()> {
    GenerateTextBuilder::new()
}

// Internal Helpers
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
            Content::Text(t) => Some(t.text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}
