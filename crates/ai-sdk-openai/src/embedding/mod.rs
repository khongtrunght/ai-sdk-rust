//! OpenAI text embedding API implementation.
//!
//! This module provides vector embedding generation through OpenAI's embedding API.
//! Text embeddings are numerical representations that capture semantic meaning,
//! enabling similarity searches, clustering, and other machine learning tasks.
//!
//! # Supported Models
//! OpenAI provides several embedding models with different capabilities:
//!
//! - **text-embedding-3-large** (3072 dimensions): Best quality embeddings for
//!   semantic search and retrieval tasks. Recommended for production use cases
//!   requiring high semantic accuracy.
//!
//! - **text-embedding-3-small** (1536 dimensions): Efficient embeddings balancing
//!   quality and performance. Suitable for most applications including search,
//!   clustering, and recommendation systems.
//!
//! - **text-embedding-ada-002** (1536 dimensions): Previous generation model.
//!   Still supported but newer models are recommended for better performance.
//!
//! # Features
//! - **Batch Processing**: Generate embeddings for multiple texts in a single API call
//!   (up to 2048 inputs per request)
//! - **Parallel Requests**: Model supports concurrent embedding requests
//! - **Dimension Customization**: Optionally reduce embedding dimensions for
//!   the 3-generation models using the `dimensions` parameter
//! - **Token Usage Tracking**: Monitor token consumption for cost analysis
//! - **User Association**: Track embeddings by user with the optional `user` parameter
//!
//! # Example
//! ```rust,ignore
//! use ai_sdk_openai::OpenAIProvider;
//! use ai_sdk_provider::ProviderV3;
//!
//! let provider = OpenAIProvider::new("your-api-key");
//! let embedder = provider.text_embedding_model("text-embedding-3-small").unwrap();
//!
//! let options = ai_sdk_provider::EmbedOptions {
//!     values: vec!["Hello world".to_string(), "Goodbye world".to_string()],
//!     provider_options: Default::default(),
//!     headers: None,
//! };
//!
//! let response = embedder.embed(options).await.unwrap();
//! for embedding in response.embeddings {
//!     println!("Embedding dimension: {}", embedding.len());
//! }
//! ```
//!
//! # OpenAI-Specific Configuration
//! The embedding module supports OpenAI-specific options through
//! [`OpenAIEmbeddingProviderOptions`]:
//! - **dimensions**: Reduce the number of dimensions in the embedding vector
//!   (only for 3-generation models)
//! - **user**: Associate the embedding generation with a specific user for tracking
//!
//! # Rate Limits and Quotas
//! OpenAI embeddings have usage-based quotas:
//! - Rate limits vary by plan (free tier, paid subscription)
//! - Token-based pricing applies
//! - Batch processing is recommended for efficiency
//!
//! # Cost Optimization
//! - Use `text-embedding-3-small` for most use cases
//! - Leverage the `dimensions` parameter to reduce costs if full dimensionality
//!   isn't needed (supported by 3-generation models)
//! - Batch multiple texts in a single call up to 2048 items

mod model;
mod options;

pub use model::OpenAIEmbeddingModel;
pub use options::OpenAIEmbeddingProviderOptions;
