use super::*;
use crate::{Result, SharedHeaders, SharedProviderOptions};
use async_trait::async_trait;
use std::future::{Future, IntoFuture};
use std::pin::Pin;

/// A builder for constructing and executing embedding requests.
///
/// This type provides a fluent interface for configuring embedding generation requests
/// before sending them to an embedding model. It allows you to set provider-specific
/// options and custom headers before execution.
///
/// # Generics
///
/// - `M`: The embedding model implementation that will process the request
/// - `VALUE`: The type of values to embed (e.g., `String` for text embeddings)
///
/// # Examples
///
/// ```ignore
/// let model = /* ... */;
/// let embeddings = model.embed(vec!["hello", "world"])
///     .send()
///     .await?;
/// ```
pub struct EmbedBuilder<'a, M: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync> {
    model: &'a M,
    options: EmbedOptions<VALUE>,
}

impl<'a, M: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync> EmbedBuilder<'a, M, VALUE> {
    /// Creates a new embedding request builder with the provided values.
    ///
    /// # Arguments
    ///
    /// * `model` - A reference to the embedding model that will process the request
    /// * `values` - The input values to be embedded, which can be any type implementing `Into<Vec<VALUE>>`
    ///
    /// # Returns
    ///
    /// A new `EmbedBuilder` instance configured with the provided values and default options.
    pub fn new(model: &'a M, values: impl Into<Vec<VALUE>>) -> Self {
        Self {
            model,
            options: EmbedOptions {
                values: values.into(),
                provider_options: None,
                headers: None,
            },
        }
    }

    /// Sets provider-specific options for the embedding request.
    ///
    /// Provider-specific options allow you to configure model-specific parameters that are
    /// not part of the standard embedding request interface. This is useful for passing
    /// additional configuration to specialized embedding providers.
    ///
    /// # Arguments
    ///
    /// * `provider_options` - A set of provider-specific options to apply to the request
    ///
    /// # Returns
    ///
    /// This builder instance for method chaining.
    pub fn provider_options(mut self, provider_options: SharedProviderOptions) -> Self {
        self.options.provider_options = Some(provider_options);
        self
    }

    /// Sets custom HTTP headers for the embedding request.
    ///
    /// Use this method to include custom HTTP headers in the request sent to the embedding
    /// service. This is commonly used for authentication tokens, custom user agents, or
    /// other provider-specific headers.
    ///
    /// # Arguments
    ///
    /// * `headers` - Custom HTTP headers to include in the request
    ///
    /// # Returns
    ///
    /// This builder instance for method chaining.
    pub fn headers(mut self, headers: SharedHeaders) -> Self {
        self.options.headers = Some(headers);
        self
    }

    /// Sends the embedding request to the model and returns the generated embeddings.
    ///
    /// This method executes the configured embedding request asynchronously, sending the
    /// input values to the embedding model for processing. The method respects all options
    /// configured through the builder.
    ///
    /// # Returns
    ///
    /// A `Result` containing the `EmbedResponse` with the generated embeddings on success,
    /// or an error if the request fails.
    pub async fn send(self) -> Result<EmbedResponse> {
        self.model.do_embed(self.options).await
    }
}

impl<'a, M: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync + 'a> IntoFuture
    for EmbedBuilder<'a, M, VALUE>
{
    type Output = Result<EmbedResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move { self.model.do_embed(self.options).await })
    }
}

/// The core trait for embedding model implementations following the v3 specification.
///
/// This trait defines the interface that all embedding models must implement to generate
/// vector representations of input values. It supports a generic `VALUE` type to enable
/// future extensibility beyond text embeddings (e.g., image embeddings, audio embeddings).
///
/// # Generic Parameters
///
/// - `VALUE`: The type of values that this model can embed (e.g., `String` for text,
///   potentially `Vec<u8>` for images in future versions). Must be `Send + Sync`.
///
/// # Design Notes
///
/// Implementations should be stateless or use `Arc`/`Box` for shared state management.
/// The trait provides metadata about the model's capabilities and limits, allowing
/// client code to optimize request batching and concurrency strategies.
#[async_trait]
pub trait EmbeddingModel<VALUE>: Send + Sync
where
    VALUE: Send + Sync,
{
    /// Returns the API specification version implemented by this model.
    ///
    /// This returns the version of the embedding model specification being used.
    /// Currently always returns `"v3"`.
    fn specification_version(&self) -> &str {
        "v3"
    }

    /// Returns the provider identifier for this embedding model.
    ///
    /// This is typically the name of the service provider (e.g., `"openai"`, `"anthropic"`,
    /// `"cohere"`). It identifies which external service provides the embedding functionality.
    ///
    /// # Examples
    ///
    /// - `"openai"` - For OpenAI's embedding models
    /// - `"cohere"` - For Cohere's embedding models
    fn provider(&self) -> &str;

    /// Returns the provider-specific model identifier.
    ///
    /// This is the model identifier as used by the provider's API. Different providers
    /// use different naming conventions for their models.
    ///
    /// # Examples
    ///
    /// - `"text-embedding-3-small"` - OpenAI's small embedding model
    /// - `"text-embedding-3-large"` - OpenAI's large embedding model
    /// - `"embed-english-v3.0"` - Cohere's English embedding model
    fn model_id(&self) -> &str;

    /// Returns the maximum number of embeddings that can be generated in a single API call.
    ///
    /// This defines the batch size limit for embedding requests to this model. When embedding
    /// large numbers of values, clients should respect this limit by splitting requests into
    /// appropriately sized batches.
    ///
    /// # Returns
    ///
    /// - `Some(n)` - The maximum number of embeddings per call is `n`
    /// - `None` - The model has no documented batch size limit
    async fn max_embeddings_per_call(&self) -> Option<usize>;

    /// Indicates whether this model supports parallel embedding requests.
    ///
    /// When `true`, multiple embedding requests can be sent to the service concurrently
    /// for improved throughput. When `false`, requests should be processed sequentially
    /// to avoid rate limiting or service errors.
    ///
    /// # Returns
    ///
    /// `true` if the model can handle multiple concurrent embedding requests, `false` otherwise.
    async fn supports_parallel_calls(&self) -> bool;

    /// Creates a builder for constructing and executing an embedding request.
    ///
    /// This is the primary way to initiate an embedding request. It provides a fluent
    /// interface for configuring the request before sending it to the model.
    ///
    /// # Arguments
    ///
    /// * `values` - The input values to be embedded, converted into a vector
    ///
    /// # Returns
    ///
    /// An `EmbedBuilder` that can be further configured with additional options before sending.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let response = model.embed(vec!["hello world"])
    ///     .headers(custom_headers)
    ///     .send()
    ///     .await?;
    /// ```
    fn embed(&self, values: impl Into<Vec<VALUE>>) -> EmbedBuilder<'_, Self, VALUE>
    where
        Self: Sized,
    {
        EmbedBuilder::new(self, values)
    }

    /// Performs the actual embedding generation for the provided values.
    ///
    /// This is the internal method that implements the core embedding functionality.
    /// Clients should prefer using the `embed()` builder method instead of calling
    /// this directly. The `do_` prefix indicates this is an internal implementation detail.
    ///
    /// # Arguments
    ///
    /// * `options` - The embedding request options, including values, headers, and provider options
    ///
    /// # Returns
    ///
    /// A `Result` containing the `EmbedResponse` with generated embeddings on success,
    /// or an error if embedding generation fails.
    ///
    /// # Implementation Notes
    ///
    /// Implementations of this method should:
    /// - Validate the input values according to model constraints
    /// - Respect the `provider_options` and `headers` in the request options
    /// - Return meaningful error messages for failures
    /// - Handle API-specific response processing and error handling
    async fn do_embed(&self, options: EmbedOptions<VALUE>) -> Result<EmbedResponse>;
}

#[async_trait]
impl<T: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync + 'static> EmbeddingModel<VALUE>
    for Box<T>
{
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn max_embeddings_per_call(&self) -> Option<usize> {
        (**self).max_embeddings_per_call().await
    }

    async fn supports_parallel_calls(&self) -> bool {
        (**self).supports_parallel_calls().await
    }

    async fn do_embed(&self, options: EmbedOptions<VALUE>) -> Result<EmbedResponse> {
        (**self).do_embed(options).await
    }
}

#[async_trait]
impl<T: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync + 'static> EmbeddingModel<VALUE>
    for std::sync::Arc<T>
{
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn max_embeddings_per_call(&self) -> Option<usize> {
        (**self).max_embeddings_per_call().await
    }

    async fn supports_parallel_calls(&self) -> bool {
        (**self).supports_parallel_calls().await
    }

    async fn do_embed(&self, options: EmbedOptions<VALUE>) -> Result<EmbedResponse> {
        (**self).do_embed(options).await
    }
}

#[async_trait]
impl<T: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync + 'static> EmbeddingModel<VALUE> for &T {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn max_embeddings_per_call(&self) -> Option<usize> {
        (**self).max_embeddings_per_call().await
    }

    async fn supports_parallel_calls(&self) -> bool {
        (**self).supports_parallel_calls().await
    }

    async fn do_embed(&self, options: EmbedOptions<VALUE>) -> Result<EmbedResponse> {
        (**self).do_embed(options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyEmbeddingModel;

    #[async_trait]
    impl EmbeddingModel<String> for DummyEmbeddingModel {
        fn provider(&self) -> &str {
            "test"
        }

        fn model_id(&self) -> &str {
            "dummy"
        }

        async fn max_embeddings_per_call(&self) -> Option<usize> {
            Some(100)
        }

        async fn supports_parallel_calls(&self) -> bool {
            true
        }

        async fn do_embed(&self, _options: EmbedOptions<String>) -> Result<EmbedResponse> {
            Ok(EmbedResponse {
                embeddings: vec![vec![0.1, 0.2, 0.3]],
                usage: Some(EmbeddingUsage { tokens: 10 }),
                provider_metadata: None,
                response: None,
            })
        }
    }

    #[tokio::test]
    async fn test_embedding_model_trait() {
        let model = DummyEmbeddingModel;
        assert_eq!(model.provider(), "test");
        assert_eq!(model.model_id(), "dummy");
        assert_eq!(model.specification_version(), "v3");
        assert_eq!(model.max_embeddings_per_call().await, Some(100));
        assert!(model.supports_parallel_calls().await);

        // Test builder
        let res = model.embed(vec!["test".to_string()]).await;
        assert!(res.is_ok());
    }
}
