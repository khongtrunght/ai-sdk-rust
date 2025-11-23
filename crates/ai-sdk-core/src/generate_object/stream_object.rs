//! Stream structured objects from language models.
//!
//! This module provides the `stream_object` function that generates validated,
//! schema-based outputs from language models with streaming support for partial results.

use super::output_strategy::{
    OutputStrategy, PartialValidation, ValidationContext, ValidationResult,
};
use super::GenerationObjectConfig;
use crate::error::StreamObjectError;
use crate::retry::RetryPolicy;
use crate::util::{is_deep_equal, parse_partial_json, ParseState};
use ai_sdk_provider::language_model::{
    CallOptions, FinishReason, LanguageModel, Message, ResponseFormat, StreamPart, Usage,
};
use ai_sdk_provider::Result;
use futures::future::BoxFuture;
use futures::stream::{Stream, StreamExt};
use serde_json::Value;
use std::future::IntoFuture;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::oneshot;

/// Builder for streaming structured objects.
pub struct StreamObjectBuilder<M, P, S> {
    model: M,
    prompt: P,
    strategy: S,
    config: GenerationObjectConfig,
}

// 1. Initial State
impl StreamObjectBuilder<(), (), ()> {
    /// Creates a new StreamObjectBuilder
    pub fn new() -> Self {
        Self {
            model: (),
            prompt: (),
            strategy: (),
            config: GenerationObjectConfig::default(),
        }
    }
}

impl Default for StreamObjectBuilder<(), (), ()> {
    fn default() -> Self {
        Self::new()
    }
}

// 2. Configuration Setters
impl<M, P, S> StreamObjectBuilder<M, P, S> {
    /// Set the schema name
    pub fn schema_name(mut self, name: impl Into<String>) -> Self {
        self.config.schema_name = Some(name.into());
        self
    }

    /// Set the schema description
    pub fn schema_description(mut self, description: impl Into<String>) -> Self {
        self.config.schema_description = Some(description.into());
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
}

// 3. State Transition: Set Model
impl<P, S> StreamObjectBuilder<(), P, S> {
    /// Set the language model to use
    pub fn model<Mod: LanguageModel + 'static>(
        self,
        model: Mod,
    ) -> StreamObjectBuilder<Arc<dyn LanguageModel>, P, S> {
        StreamObjectBuilder {
            model: Arc::new(model),
            prompt: self.prompt,
            strategy: self.strategy,
            config: self.config,
        }
    }
}

// 4. State Transition: Set Prompt
impl<M, S> StreamObjectBuilder<M, (), S> {
    /// Set the prompt from a string
    pub fn prompt(self, prompt: impl Into<String>) -> StreamObjectBuilder<M, Vec<Message>, S> {
        let text = prompt.into();
        let messages = vec![Message::User {
            content: vec![ai_sdk_provider::language_model::UserContentPart::Text { text }],
        }];
        StreamObjectBuilder {
            model: self.model,
            prompt: messages,
            strategy: self.strategy,
            config: self.config,
        }
    }

    /// Set the prompt from messages
    pub fn messages(self, messages: Vec<Message>) -> StreamObjectBuilder<M, Vec<Message>, S> {
        StreamObjectBuilder {
            model: self.model,
            prompt: messages,
            strategy: self.strategy,
            config: self.config,
        }
    }
}

// 5. State Transition: Set Output Strategy
impl<M, P> StreamObjectBuilder<M, P, ()> {
    /// Set the output strategy
    pub fn output_strategy<Strat: OutputStrategy + 'static>(
        self,
        strategy: Strat,
    ) -> StreamObjectBuilder<M, P, Arc<Strat>> {
        StreamObjectBuilder {
            model: self.model,
            prompt: self.prompt,
            strategy: Arc::new(strategy),
            config: self.config,
        }
    }
}

// 6. Execution Logic
impl<S> StreamObjectBuilder<Arc<dyn LanguageModel>, Vec<Message>, Arc<S>>
where
    S: OutputStrategy + 'static,
{
    /// Execute the streaming object generation
    pub async fn execute(
        self,
    ) -> std::result::Result<StreamObjectResult<S::Partial, S::Result>, StreamObjectError> {
        let model = self.model;
        let messages = self.prompt;
        let strategy = self.strategy;
        let config = self.config;

        // Get schema from strategy
        let schema = strategy.json_schema().await;

        // Prepare call options
        let options = CallOptions {
            prompt: messages.clone().into(),
            response_format: Some(ResponseFormat::Json {
                schema: schema.clone(),
                name: config.schema_name,
                description: config.schema_description,
            }),
            temperature: config.temperature,
            max_output_tokens: config.max_tokens,
            tools: None, // No tools in object mode
            tool_choice: None,
            ..Default::default()
        };

        // Call model streaming with retry
        let stream_response = config
            .retry_policy
            .retry(|| {
                let model = model.clone();
                let options = options.clone();
                async move { model.do_stream(options).await }
            })
            .await?;

        // Create channels for final results
        let (object_tx, object_rx) = oneshot::channel();
        let (usage_tx, usage_rx) = oneshot::channel();

        // Transform stream
        let partial_stream =
            create_partial_stream(stream_response.stream, strategy, object_tx, usage_tx);

        Ok(StreamObjectResult {
            partial_object_stream: Box::pin(partial_stream),
            object: object_rx,
            usage: usage_rx,
        })
    }
}

// 7. IntoFuture Implementation
impl<S> IntoFuture for StreamObjectBuilder<Arc<dyn LanguageModel>, Vec<Message>, Arc<S>>
where
    S: OutputStrategy + 'static,
{
    type Output = std::result::Result<StreamObjectResult<S::Partial, S::Result>, StreamObjectError>;
    type IntoFuture = BoxFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.execute())
    }
}

/// Creates a new StreamObjectBuilder
pub fn stream_object() -> StreamObjectBuilder<(), (), ()> {
    StreamObjectBuilder::new()
}

/// Part of a streaming object result.
#[derive(Debug)]
pub enum ObjectStreamPart<P> {
    /// Partial object update
    Object {
        /// The partial object
        object: P,
    },
    /// Text delta that was processed
    TextDelta {
        /// The text delta
        text_delta: String,
    },
    /// Stream finished
    Finish {
        /// Why the stream finished
        finish_reason: FinishReason,
    },
    /// Error during streaming
    Error {
        /// The error message
        error: String,
    },
}

/// Result of streaming object generation.
pub struct StreamObjectResult<P, R> {
    /// Stream of partial objects as they're generated
    pub partial_object_stream: Pin<Box<dyn Stream<Item = ObjectStreamPart<P>> + Send>>,
    /// Receiver for the final object (once complete)
    pub object: oneshot::Receiver<R>,
    /// Receiver for the final usage statistics
    pub usage: oneshot::Receiver<Usage>,
}

/// Creates a partial object stream from the model's stream.
fn create_partial_stream<S: OutputStrategy + 'static>(
    mut model_stream: Pin<Box<dyn Stream<Item = Result<StreamPart>> + Send>>,
    strategy: Arc<S>,
    object_tx: oneshot::Sender<S::Result>,
    usage_tx: oneshot::Sender<Usage>,
) -> impl Stream<Item = ObjectStreamPart<S::Partial>> {
    async_stream::stream! {
        let mut accumulated_text = String::new();
        let mut text_delta = String::new();
        let mut latest_object_json: Option<Value> = None;
        let mut latest_object: Option<S::Partial> = None;
        let mut is_first_delta = true;

        while let Some(chunk_result) = model_stream.next().await {
            match chunk_result {
                Ok(StreamPart::TextDelta { delta, .. }) => {
                    accumulated_text.push_str(&delta);
                    text_delta.push_str(&delta);

                    // Parse partial JSON
                    let parse_result = parse_partial_json(Some(&accumulated_text));

                    if let Some(current_json) = parse_result.value {
                        // Check if JSON changed
                        let json_changed = match &latest_object_json {
                            Some(prev) => !is_deep_equal(prev, &current_json),
                            None => true,
                        };

                        if json_changed {
                            // Validate partial
                            let is_final_delta = parse_result.state == ParseState::SuccessfulParse;
                            let validation = strategy
                                .validate_partial_result(
                                    current_json.clone(),
                                    text_delta.clone(),
                                    is_first_delta,
                                    is_final_delta,
                                    latest_object.as_ref(),
                                )
                                .await;

                            match validation {
                                ValidationResult::Success {
                                    value: PartialValidation {
                                        partial,
                                        text_delta: processed_delta,
                                    },
                                    ..
                                } => {
                                    // Check if object changed (deep equality for the partial object)
                                    let object_changed = match &latest_object {
                                        Some(_prev) => {
                                            // For now, assume changed if JSON changed
                                            // TODO: Implement deep equality for generic types
                                            true
                                        }
                                        None => true,
                                    };

                                    if object_changed {
                                        latest_object_json = Some(current_json);
                                        latest_object = Some(partial.clone());
                                        is_first_delta = false;

                                        // Emit object and text delta
                                        yield ObjectStreamPart::Object { object: partial };
                                        if !processed_delta.is_empty() {
                                            yield ObjectStreamPart::TextDelta {
                                                text_delta: processed_delta,
                                            };
                                        }

                                        text_delta.clear();
                                    }
                                }
                                ValidationResult::Failure { .. } => {
                                    // Don't emit error for partial validation failures
                                    // Just skip this update and wait for more data
                                }
                            }
                        }
                    }
                }
                Ok(StreamPart::Finish {
                    usage,
                    finish_reason,
                    ..
                }) => {
                    // Validate final result
                    let final_json = parse_partial_json(Some(&accumulated_text)).value;
                    let context = ValidationContext {
                        text: accumulated_text.clone(),
                        response: None,
                        usage: usage.clone(),
                    };

                    let validation = strategy.validate_final_result(final_json, context).await;

                    match validation {
                        ValidationResult::Success { value: result, .. } => {
                            let _ = object_tx.send(result);
                        }
                        ValidationResult::Failure { error, .. } => {
                            yield ObjectStreamPart::Error {
                                error: error.to_string(),
                            };
                        }
                    }

                    let _ = usage_tx.send(usage);
                    yield ObjectStreamPart::Finish { finish_reason };
                    break;
                }
                Err(e) => {
                    yield ObjectStreamPart::Error {
                        error: e.to_string(),
                    };
                    break;
                }
                _ => {
                    // Ignore other stream parts (metadata, etc.)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    // Note: These tests would require a mock LanguageModel implementation
    // For now, they serve as documentation of the expected API
}
