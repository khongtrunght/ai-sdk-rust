use super::*;
use crate::{Error, Result, SharedHeaders, SharedProviderMetadata};
use async_trait::async_trait;
use std::collections::HashMap;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::Arc;
use tokio_stream::Stream;

macro_rules! impl_call_options {
    () => {
        /// Maximum number of tokens to generate
        pub fn max_tokens(mut self, max_tokens: u32) -> Self {
            self.options.max_output_tokens = Some(max_tokens);
            self
        }

        /// Sampling temperature (0.0 to 2.0)
        pub fn temperature(mut self, temperature: f32) -> Self {
            self.options.temperature = Some(temperature);
            self
        }

        /// Sequences that will stop generation
        pub fn stop_sequences(mut self, sequences: Vec<String>) -> Self {
            self.options.stop_sequences = Some(sequences);
            self
        }

        /// Nucleus sampling parameter (0.0 to 1.0)
        pub fn top_p(mut self, top_p: f32) -> Self {
            self.options.top_p = Some(top_p);
            self
        }

        /// Top-k sampling parameter
        pub fn top_k(mut self, top_k: u32) -> Self {
            self.options.top_k = Some(top_k);
            self
        }

        /// Presence penalty (-2.0 to 2.0)
        pub fn presence_penalty(mut self, penalty: f32) -> Self {
            self.options.presence_penalty = Some(penalty);
            self
        }

        /// Frequency penalty (-2.0 to 2.0)
        pub fn frequency_penalty(mut self, penalty: f32) -> Self {
            self.options.frequency_penalty = Some(penalty);
            self
        }

        /// Random seed for deterministic generation
        pub fn seed(mut self, seed: i64) -> Self {
            self.options.seed = Some(seed);
            self
        }

        /// Tools available for the model
        pub fn tools(mut self, tools: Vec<Tool>) -> Self {
            self.options.tools = Some(tools);
            self
        }

        /// Tool choice strategy
        pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
            self.options.tool_choice = Some(choice);
            self
        }

        /// Force a specific response format (JSON/Text)
        pub fn response_format(mut self, format: ResponseFormat) -> Self {
            self.options.response_format = Some(format);
            self
        }

        /// Set custom headers
        pub fn headers(mut self, headers: HashMap<String, String>) -> Self {
            self.options.headers = Some(headers);
            self
        }

        /// Helper: Add a single header (merges with existing)
        pub fn header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
            let headers = self.options.headers.get_or_insert_with(HashMap::new);
            headers.insert(key.into(), value.into());
            self
        }
    };
}

/// Builder for non-streaming generation requests.
#[derive(Clone)]
pub struct GenerateBuilder<'a, M: LanguageModel + ?Sized> {
    model: &'a M,
    options: CallOptions,
    init_error: Option<Arc<Error>>,
}

impl<'a, M: LanguageModel + ?Sized> GenerateBuilder<'a, M> {
    /// Create a new generate builder
    pub fn new(model: &'a M, prompt_result: std::result::Result<Prompt, Error>) -> Self {
        match prompt_result {
            Ok(prompt) => Self {
                model,
                options: CallOptions {
                    prompt,
                    ..Default::default()
                },
                init_error: None,
            },
            Err(e) => Self {
                model,
                options: CallOptions::default(),
                init_error: Some(Arc::new(e)),
            },
        }
    }

    impl_call_options!();

    /// Send the generation request
    pub async fn send(self) -> Result<GenerateResponse> {
        if let Some(err) = self.init_error {
            // We have to return the error. Since we can't move out of Arc,
            // and Error is a Box<dyn std::error::Error>, we can recreate it
            // from the string representation if we can't clone it.
            // Or better, we just return a new generic error wrapping the old one.
            return Err(format!("Initialization error: {}", err).into());
        }
        self.model.do_generate(self.options).await
    }
}

// Allows `model.generate(p).await` syntax
impl<'a, M: LanguageModel + ?Sized> IntoFuture for GenerateBuilder<'a, M> {
    type Output = Result<GenerateResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        if let Some(err) = self.init_error {
            return Box::pin(async move { Err(format!("Initialization error: {}", err).into()) });
        }
        let model = self.model;
        let options = self.options;
        Box::pin(async move { model.do_generate(options).await })
    }
}

/// Builder for streaming generation requests.
#[derive(Clone)]
pub struct StreamBuilder<'a, M: LanguageModel + ?Sized> {
    model: &'a M,
    options: CallOptions,
    init_error: Option<Arc<Error>>,
}

impl<'a, M: LanguageModel + ?Sized> StreamBuilder<'a, M> {
    /// Create a new stream builder
    pub fn new(model: &'a M, prompt_result: std::result::Result<Prompt, Error>) -> Self {
        match prompt_result {
            Ok(prompt) => Self {
                model,
                options: CallOptions {
                    prompt,
                    ..Default::default()
                },
                init_error: None,
            },
            Err(e) => Self {
                model,
                options: CallOptions::default(),
                init_error: Some(Arc::new(e)),
            },
        }
    }

    impl_call_options!();

    /// Explicitly execute the request
    pub async fn send(self) -> Result<StreamResponse> {
        if let Some(err) = self.init_error {
            return Err(format!("Initialization error: {}", err).into());
        }
        self.model.do_stream(self.options).await
    }
}

// Allows `model.stream(p).await` syntax
impl<'a, M: LanguageModel + ?Sized> IntoFuture for StreamBuilder<'a, M> {
    type Output = Result<StreamResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        if let Some(err) = self.init_error {
            return Box::pin(async move { Err(format!("Initialization error: {}", err).into()) });
        }
        let model = self.model;
        let options = self.options;
        Box::pin(async move { model.do_stream(options).await })
    }
}

#[async_trait]
/// The LanguageModel trait defines the interface for language models
pub trait LanguageModel: Send + Sync {
    /// Return the specification version of the model
    fn specification_version(&self) -> &str {
        "v3"
    }

    /// Return the provider ID
    fn provider(&self) -> &str;
    /// Return the model ID
    fn model_id(&self) -> &str;

    /// Return a map of supported URLs
    async fn supported_urls(&self) -> HashMap<String, Vec<String>> {
        HashMap::new()
    }

    /// Creates a builder for a non-streaming generation request.
    ///
    /// Usage:
    /// ```rust,ignore
    /// let res = model.generate(prompt)
    ///     .temperature(0.7)
    ///     .await?;
    /// ```
    fn generate<P>(&self, prompt: P) -> GenerateBuilder<'_, Self>
    where
        Self: Sized,
        P: TryInto<Prompt>,
        Error: From<P::Error>,
    {
        let result = prompt.try_into().map_err(Error::from);
        GenerateBuilder::new(self, result)
    }

    /// Creates a builder for a streaming generation request.
    ///
    /// Usage:
    /// ```rust,ignore
    /// let stream = model.stream(prompt)
    ///     .max_tokens(500)
    ///     .await?;
    /// ```
    fn stream<P>(&self, prompt: P) -> StreamBuilder<'_, Self>
    where
        Self: Sized,
        P: TryInto<Prompt>,
        Error: From<P::Error>,
    {
        let result = prompt.try_into().map_err(Error::from);
        StreamBuilder::new(self, result)
    }

    /// Generate a language model output (non-streaming).
    /// Implementors should implement this method.
    async fn do_generate(&self, options: CallOptions) -> Result<GenerateResponse>;

    /// Generate a language model output (streaming).
    /// Implementors should implement this method.
    async fn do_stream(&self, options: CallOptions) -> Result<StreamResponse>;
}

#[async_trait]
impl<T: LanguageModel + ?Sized> LanguageModel for Box<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }
    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn supported_urls(&self) -> HashMap<String, Vec<String>> {
        (**self).supported_urls().await
    }

    async fn do_generate(&self, options: CallOptions) -> Result<GenerateResponse> {
        (**self).do_generate(options).await
    }

    async fn do_stream(&self, options: CallOptions) -> Result<StreamResponse> {
        (**self).do_stream(options).await
    }
}

#[async_trait]
impl<T: LanguageModel + ?Sized> LanguageModel for std::sync::Arc<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }
    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn supported_urls(&self) -> HashMap<String, Vec<String>> {
        (**self).supported_urls().await
    }

    async fn do_generate(&self, options: CallOptions) -> Result<GenerateResponse> {
        (**self).do_generate(options).await
    }

    async fn do_stream(&self, options: CallOptions) -> Result<StreamResponse> {
        (**self).do_stream(options).await
    }
}

#[async_trait]
impl<T: LanguageModel + ?Sized> LanguageModel for &T {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }
    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn supported_urls(&self) -> HashMap<String, Vec<String>> {
        (**self).supported_urls().await
    }

    async fn do_generate(&self, options: CallOptions) -> Result<GenerateResponse> {
        (**self).do_generate(options).await
    }

    async fn do_stream(&self, options: CallOptions) -> Result<StreamResponse> {
        (**self).do_stream(options).await
    }
}

/// Response from do_generate
#[derive(Debug, Clone)]
pub struct GenerateResponse {
    /// Generated content parts
    pub content: Vec<Content>,
    /// Reason why generation finished
    pub finish_reason: FinishReason,
    /// Token usage information
    pub usage: Usage,
    /// Provider-specific metadata
    pub provider_metadata: Option<SharedProviderMetadata>,
    /// Information about the request
    pub request: Option<RequestInfo>,
    /// Information about the response
    pub response: Option<ResponseInfo>,
    /// Warnings about the call
    pub warnings: Vec<CallWarning>,
}

/// Response from do_stream
pub struct StreamResponse {
    /// Stream of response parts
    pub stream: std::pin::Pin<Box<dyn Stream<Item = Result<StreamPart>> + Send>>,
    /// Information about the request
    pub request: Option<RequestInfo>,
    /// Information about the response
    pub response: Option<ResponseInfo>,
}

/// Information about the request sent to the provider
#[derive(Debug, Clone)]
pub struct RequestInfo {
    /// Request body sent to the provider
    pub body: Option<serde_json::Value>,
}

/// Information about the response from the provider
#[derive(Debug, Clone)]
pub struct ResponseInfo {
    /// Response headers from the provider
    pub headers: Option<SharedHeaders>,
    /// Response body from the provider
    pub body: Option<serde_json::Value>,
    /// Provider's response ID
    pub id: Option<String>,
    /// Response timestamp
    pub timestamp: Option<String>,
    /// Actual model used (may differ from requested)
    pub model_id: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyModel;

    #[async_trait]
    impl LanguageModel for DummyModel {
        fn provider(&self) -> &str {
            "test"
        }
        fn model_id(&self) -> &str {
            "dummy"
        }

        async fn do_generate(&self, _opts: CallOptions) -> Result<GenerateResponse> {
            unimplemented!()
        }

        async fn do_stream(&self, _opts: CallOptions) -> Result<StreamResponse> {
            unimplemented!()
        }
    }

    #[test]
    fn test_trait_implementation() {
        let model = DummyModel;
        assert_eq!(model.provider(), "test");
        assert_eq!(model.specification_version(), "v3");
    }
}
