use super::*;
use crate::{Result, SharedHeaders, SharedProviderOptions};
use async_trait::async_trait;
use std::future::{Future, IntoFuture};
use std::pin::Pin;

/// Builder for embedding requests.
pub struct EmbedBuilder<'a, M: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync> {
    model: &'a M,
    options: EmbedOptions<VALUE>,
}

impl<'a, M: EmbeddingModel<VALUE> + ?Sized, VALUE: Send + Sync> EmbedBuilder<'a, M, VALUE> {
    /// Create a new embedding request builder.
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

    /// Provider-specific options
    pub fn provider_options(mut self, provider_options: SharedProviderOptions) -> Self {
        self.options.provider_options = Some(provider_options);
        self
    }

    /// Custom headers
    pub fn headers(mut self, headers: SharedHeaders) -> Self {
        self.options.headers = Some(headers);
        self
    }

    /// Send the embedding request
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

/// Main embedding model trait (v3 specification)
///
/// VALUE is the type of the values that the model can embed.
/// This will allow us to go beyond text embeddings in the future,
/// e.g. to support image embeddings.
#[async_trait]
pub trait EmbeddingModel<VALUE>: Send + Sync
where
    VALUE: Send + Sync,
{
    /// Specification version (always "v3")
    fn specification_version(&self) -> &str {
        "v3"
    }

    /// Provider ID (e.g., "openai")
    fn provider(&self) -> &str;

    /// Provider-specific model ID (e.g., "text-embedding-3-small")
    fn model_id(&self) -> &str;

    /// Limit of how many embeddings can be generated in a single API call.
    ///
    /// Returns None for models that do not have a limit.
    async fn max_embeddings_per_call(&self) -> Option<usize>;

    /// True if the model can handle multiple embedding calls in parallel.
    async fn supports_parallel_calls(&self) -> bool;

    /// Creates a builder for an embedding request.
    fn embed(&self, values: impl Into<Vec<VALUE>>) -> EmbedBuilder<'_, Self, VALUE>
    where
        Self: Sized,
    {
        EmbedBuilder::new(self, values)
    }

    /// Generates a list of embeddings for the given input values.
    ///
    /// Naming: "do" prefix to prevent accidental direct usage of the method by the user.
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
