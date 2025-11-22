use crate::retry::RetryPolicy;

pub mod batch;
pub mod single;

/// Configuration for embedding operations
#[derive(Clone, Default)]
pub struct EmbeddingConfig {
    /// Retry policy for API calls
    pub retry_policy: RetryPolicy,
    /// Maximum number of parallel API calls (only used for embed_many)
    pub max_parallel_calls: Option<usize>,
}

pub use batch::{embed_many, EmbedManyBuilder, EmbedManyResult};
pub use single::{embed, EmbedBuilder, EmbedResult};
