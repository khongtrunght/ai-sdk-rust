//! Reranking model provider interface and types.
//!
//! This module provides a comprehensive interface for semantic reranking of documents,
//! enabling applications to order search results or candidate items based on relevance
//! to a query using various AI provider backends. It defines the core traits and data
//! structures for configuring reranking requests and handling ranked results.
//!
//! # Overview
//!
//! The reranking module allows developers to:
//! - Reorder documents or candidates by relevance to a query
//! - Leverage semantic understanding for improved ranking
//! - Receive detailed relevance scores and rankings
//! - Integrate reranking into information retrieval pipelines
//! - Access provider-specific quality metrics
//!
//! # Core Types
//!
//! - [`RerankingModel`] - The main trait that providers implement for semantic reranking services
//! - [`RerankOptions`] - Configuration parameters for reranking requests (query, top-k, batch size)
//! - [`Documents`] - Collection of documents to be reranked with optional metadata
//! - [`RerankResponse`] - The response structure containing reranked items with relevance scores
//! - [`RankingItem`] - Individual ranking result with document index, score, and metadata
//! - [`crate::reranking_model::ResponseInfo`] - Response metadata including processing time and provider information
//!
//! # Usage Example
//!
//! ```ignore
//! use ai_sdk_provider::reranking_model::{RerankingModel, RerankOptions, Documents};
//!
//! // Obtain an implementation of RerankingModel from a provider
//! let model = provider.reranking_model("rerank-v1");
//!
//! // Prepare documents to rerank
//! let documents = Documents::new(vec![
//!     "The quick brown fox jumps over the lazy dog",
//!     "Machine learning is a subset of artificial intelligence",
//!     "Rust is a systems programming language",
//! ]);
//!
//! // Configure reranking parameters
//! let options = RerankOptions::default()
//!     .with_query("Which document is about programming?")
//!     .with_top_k(2);
//!
//! // Perform reranking
//! let response = model.rerank(options).await?;
//!
//! // Access ranked results
//! for item in response.items() {
//!     println!("Document {}: relevance score {:.4}",
//!         item.index(),
//!         item.relevance_score()
//!     );
//! }
//! ```
//!
//! # Use Cases
//!
//! Reranking is particularly useful for:
//! - Search result refinement after initial BM25 or semantic retrieval
//! - Candidate list optimization in recommendation systems
//! - Query-document relevance scoring in information retrieval
//! - Improving ranking quality in retrieval-augmented generation (RAG) systems
//! - Multi-stage ranking pipelines combining multiple retrieval methods
//!
//! # Implementation Notes
//!
//! Providers implementing the [`RerankingModel`] trait must handle:
//! - Query validation and preprocessing
//! - Document list parsing and validation
//! - Relevance score computation using semantic embeddings
//! - Top-k filtering to return only the highest-ranked items
//! - Batch processing for efficient handling of large document sets
//! - Error handling and provider-specific error mappings
//! - Metadata preservation through the reranking process

mod rerank_options;
mod rerank_response;
mod trait_def;

pub use rerank_options::{Documents, RerankOptions};
pub use rerank_response::{RankingItem, RerankResponse, ResponseInfo};
pub use trait_def::RerankingModel;
