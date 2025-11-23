//! Embedding generation for converting text into vector representations.
//!
//! This module provides functionality for generating embeddings, which are
//! numerical vector representations of text. Embeddings capture semantic meaning
//! and are useful for tasks like similarity comparison, clustering, and retrieval.
//!
//! ## Single Embedding
//!
//! For embedding a single text input, use the `embed()` function or `EmbedBuilder`.
//!
//! ## Batch Embeddings
//!
//! For embedding multiple texts efficiently, use the `embed_many()` function or
//! `EmbedManyBuilder`, which supports parallel API calls for better performance.

use crate::retry::RetryPolicy;

pub mod batch;
pub mod single;

/// Configuration parameters for embedding operations.
///
/// This structure holds settings that apply to both single and batch embedding
/// operations, including retry policies and concurrency limits.
#[derive(Clone, Default)]
pub struct EmbeddingConfig {
    /// Policy for retrying failed embedding API requests.
    ///
    /// Defines automatic retry behavior for transient failures such as rate limits
    /// or temporary service unavailability. Permanent errors are not retried.
    pub retry_policy: RetryPolicy,
    /// Maximum number of parallel API calls for batch operations.
    ///
    /// Only used in `embed_many()` to control concurrency when processing multiple
    /// texts. If `None`, implementations may choose a reasonable default.
    /// Helps manage resource usage and API rate limits.
    pub max_parallel_calls: Option<usize>,
}

pub use batch::{embed_many, EmbedManyBuilder, EmbedManyResult};
pub use single::{embed, EmbedBuilder, EmbedResult};
