use super::{Documents, RerankOptions, RerankResponse};
use crate::{Result, SharedHeaders, SharedProviderOptions};
use async_trait::async_trait;
use std::future::{Future, IntoFuture};
use std::pin::Pin;

/// Builder for reranking requests.
pub struct RerankBuilder<'a, M: RerankingModel + ?Sized> {
    model: &'a M,
    options: RerankOptions,
}

impl<'a, M: RerankingModel + ?Sized> RerankBuilder<'a, M> {
    pub fn new(model: &'a M, query: impl Into<String>, documents: Documents) -> Self {
        Self {
            model,
            options: RerankOptions {
                documents,
                query: query.into(),
                top_n: None,
                abort_signal: None,
                provider_options: None,
                headers: None,
            },
        }
    }

    /// Limit to return only the top N documents
    pub fn top_n(mut self, top_n: usize) -> Self {
        self.options.top_n = Some(top_n);
        self
    }

    /// Provider-specific options.
    pub fn provider_options(mut self, provider_options: SharedProviderOptions) -> Self {
        self.options.provider_options = Some(provider_options);
        self
    }

    /// Abort signal for cancelling the operation.
    pub fn abort_signal(mut self, abort_signal: tokio::sync::watch::Receiver<bool>) -> Self {
        self.options.abort_signal = Some(abort_signal);
        self
    }

    /// Custom headers.
    pub fn headers(mut self, headers: SharedHeaders) -> Self {
        self.options.headers = Some(headers);
        self
    }

    /// Send the reranking request.
    pub async fn send(self) -> Result<RerankResponse> {
        self.model.do_rerank(self.options).await
    }
}

impl<'a, M: RerankingModel + ?Sized> IntoFuture for RerankBuilder<'a, M> {
    type Output = Result<RerankResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move { self.model.do_rerank(self.options).await })
    }
}

/// Specification for a reranking model that implements the reranking model interface version 3.
#[async_trait]
pub trait RerankingModel: Send + Sync {
    /// The reranking model must specify which reranking model interface version it implements.
    /// This returns "v3" for all implementations of this trait.
    fn specification_version(&self) -> &str {
        "v3"
    }

    /// Provider ID (e.g., "cohere", "anthropic")
    fn provider(&self) -> &str;

    /// Provider-specific model ID
    fn model_id(&self) -> &str;

    /// Creates a builder for a reranking request.
    fn rerank(&self, query: impl Into<String>, documents: Documents) -> RerankBuilder<'_, Self>
    where
        Self: Sized,
    {
        RerankBuilder::new(self, query, documents)
    }

    /// Rerank a list of documents using the query.
    ///
    /// # Arguments
    ///
    /// * `options` - The reranking options including documents, query, and optional top-N limit
    ///
    /// # Returns
    ///
    /// A `RerankResponse` containing the ranked list of documents sorted by relevance score
    ///
    /// Naming: "do" prefix to prevent accidental direct usage of the method by the user.
    async fn do_rerank(&self, options: RerankOptions) -> Result<RerankResponse>;
}

#[async_trait]
impl<T: RerankingModel + ?Sized> RerankingModel for Box<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_rerank(&self, options: RerankOptions) -> Result<RerankResponse> {
        (**self).do_rerank(options).await
    }
}

#[async_trait]
impl<T: RerankingModel + ?Sized> RerankingModel for std::sync::Arc<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_rerank(&self, options: RerankOptions) -> Result<RerankResponse> {
        (**self).do_rerank(options).await
    }
}

#[async_trait]
impl<T: RerankingModel + ?Sized> RerankingModel for &T {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_rerank(&self, options: RerankOptions) -> Result<RerankResponse> {
        (**self).do_rerank(options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reranking_model::{Documents, RankingItem};

    struct TestRerankingModel;

    #[async_trait]
    impl RerankingModel for TestRerankingModel {
        fn provider(&self) -> &str {
            "test"
        }

        fn model_id(&self) -> &str {
            "test-model"
        }

        async fn do_rerank(&self, _options: RerankOptions) -> Result<RerankResponse> {
            Ok(RerankResponse {
                ranking: vec![
                    RankingItem {
                        index: 2,
                        relevance_score: 0.95,
                    },
                    RankingItem {
                        index: 0,
                        relevance_score: 0.75,
                    },
                    RankingItem {
                        index: 1,
                        relevance_score: 0.50,
                    },
                ],
                provider_metadata: None,
                warnings: None,
                response: None,
            })
        }
    }

    #[tokio::test]
    async fn test_reranking_model_trait() {
        let model = TestRerankingModel;

        assert_eq!(model.provider(), "test");
        assert_eq!(model.model_id(), "test-model");
        assert_eq!(model.specification_version(), "v3");

        let documents = Documents::Text {
            values: vec!["doc1".into(), "doc2".into(), "doc3".into()],
        };

        // Test builder
        let response = model
            .rerank("test query", documents)
            .top_n(3)
            .await
            .unwrap();

        assert_eq!(response.ranking.len(), 3);
        assert_eq!(response.ranking[0].index, 2);
        assert_eq!(response.ranking[0].relevance_score, 0.95);
    }
}
