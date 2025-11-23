//! Embedding Model v3 Specification Implementation
//!
//! This module provides the core abstractions and types for working with embedding models.
//! It defines a unified interface for interacting with various embedding providers while
//! allowing flexibility in implementation details.
//!
//! # Overview
//!
//! Embedding models convert input values (typically text, but extensible to other modalities)
//! into fixed-size vector representations. These vectors capture semantic meaning and can be
//! used for similarity searches, clustering, and other machine learning tasks.
//!
//! # Core Trait
//!
//! The [`EmbeddingModel`] trait is the main interface you'll interact with. It provides:
//! - Methods to query model capabilities (`provider()`, `model_id()`, etc.)
//! - A builder-based API for constructing embedding requests via [`crate::embedding_model::EmbedBuilder`]
//! - Metadata about batching and parallelization constraints
//!
//! # Basic Usage
//!
//! ```ignore
//! // Get a reference to an embedding model implementation
//! let model = /* ... */;
//!
//! // Create an embedding request using the builder pattern
//! let response = model
//!     .embed(vec!["hello", "world"])
//!     .headers(custom_headers)
//!     .send()
//!     .await?;
//!
//! // Access the generated embeddings
//! for embedding in response.embeddings {
//!     println!("Embedding dimension: {}", embedding.len());
//! }
//! ```
//!
//! # Types
//!
//! - [`EmbeddingModel`]: The main trait for embedding model implementations
//! - [`crate::embedding_model::EmbedBuilder`]: Builder for constructing embedding requests
//! - [`EmbedOptions`]: Configuration options for a single embedding request
//! - [`EmbedResponse`]: The response containing generated embeddings and metadata
//! - [`Embedding`]: A single vector embedding
//! - [`EmbeddingUsage`]: Token usage information for the embedding operation
//!
//! # Versioning
//!
//! This module implements version 3 of the embedding model specification, ensuring
//! compatibility and consistency across different provider implementations.

/// Configuration options for embedding generation requests
pub mod embed_options;
/// Response types returned from embedding generation operations
pub mod embed_response;
/// Core trait definition for embedding model implementations
pub mod trait_def;

pub use embed_options::EmbedOptions;
pub use embed_response::{EmbedResponse, Embedding, EmbeddingUsage, ResponseInfo};
pub use trait_def::{EmbedBuilder, EmbeddingModel};
