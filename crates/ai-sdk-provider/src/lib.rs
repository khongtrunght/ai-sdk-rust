//! # AI SDK Provider Specification (v3)
//!
//! Provider interface specification defining trait-based contracts for AI model implementations.
//! This crate establishes the core abstractions that enable provider-agnostic AI applications
//! through standardized interfaces for language models, embeddings, image generation, speech
//! synthesis, transcription, and document reranking.
//!
//! ## Architecture
//!
//! The specification employs a trait-based design where each AI capability is represented by
//! a dedicated trait (e.g., `LanguageModel`, `EmbeddingModel`). Provider implementations
//! satisfy these traits to expose their services through a uniform API surface.
//!
//! ### Supported Model Types
//!
//! - **Language Models** - Text generation, chat completion, and conversational AI
//! - **Embedding Models** - Vector representations for semantic text similarity
//! - **Image Models** - Text-to-image and image-to-image generation
//! - **Speech Models** - Text-to-speech synthesis with voice customization
//! - **Transcription Models** - Speech-to-text conversion with timestamps
//! - **Reranking Models** - Semantic document reordering by relevance
//!
//! ## Usage
//!
//! Provider traits expose low-level `do_*` methods for direct model interaction and
//! high-level builder methods for ergonomic usage with optional parameters.
//!
//! ```rust,ignore
//! use ai_sdk_provider::{LanguageModel, CallOptions, Message, UserContentPart};
//!
//! async fn generate_text<M: LanguageModel>(model: &M) {
//!     let options = CallOptions {
//!         prompt: vec![Message::User {
//!             content: vec![UserContentPart::Text {
//!                 text: "Explain quantum entanglement".to_string(),
//!             }],
//!         }].into(),
//!         max_output_tokens: Some(500),
//!         temperature: Some(0.7),
//!         ..Default::default()
//!     };
//!
//!     let response = model.do_generate(options).await.unwrap();
//!     println!("Generated: {:?}", response.content);
//! }
//! ```
//!
//! ## Provider Implementations
//!
//! Reference implementations maintained in companion crates:
//!
//! - [`ai-sdk-openai`] - OpenAI GPT, DALL-E, Whisper, and embeddings
//!
//! ## Version Compatibility
//!
//! This crate implements specification version 3. Provider implementations must return "v3"
//! from their `specification_version()` method to ensure compatibility with this interface.
//!
//! [`ai-sdk-openai`]: https://crates.io/crates/ai-sdk-openai

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

/// Embedding model interfaces and types for text embedding generation.
pub mod embedding_model;
/// Error types used across various operations.
pub mod error;
/// Image model interfaces and types for image generation.
pub mod image_model;
/// JSON value types for provider metadata and structured data.
pub mod json_value;
/// Language model interfaces and types for text generation and chat completion.
pub mod language_model;
/// Provider trait for AI model factories.
pub mod provider;
/// Reranking model interfaces and types for document reranking.
pub mod reranking_model;
/// Shared types and utilities used across all model types.
pub mod shared;
/// Speech model interfaces and types for text-to-speech synthesis.
pub mod speech_model;
/// Transcription model interfaces and types for speech-to-text transcription.
pub mod transcription_model;

// Re-export commonly used types
pub use embedding_model::{EmbedOptions, EmbedResponse, Embedding, EmbeddingModel, EmbeddingUsage};
pub use image_model::{
    CallWarning as ImageCallWarning, ImageData, ImageGenerateOptions, ImageGenerateResponse,
    ImageModel, ImageProviderMetadata,
};
pub use json_value::{JsonArray, JsonObject, JsonValue};
pub use language_model::{
    CallOptions, Content, FinishReason, GenerateResponse, LanguageModel, StreamPart,
    StreamResponse, Usage,
};
pub use provider::ProviderV3;
pub use reranking_model::{
    Documents, RankingItem, RerankOptions, RerankResponse, RerankingModel,
    ResponseInfo as RerankingResponseInfo,
};
pub use shared::{SharedHeaders, SharedProviderMetadata, SharedProviderOptions, SharedWarning};
pub use speech_model::{
    AudioData, CallWarning as SpeechCallWarning, SpeechGenerateOptions, SpeechGenerateResponse,
    SpeechModel,
};
pub use transcription_model::{
    AudioInput, CallWarning as TranscriptionCallWarning, RequestInfo as TranscriptionRequestInfo,
    ResponseInfo as TranscriptionResponseInfo, TranscriptionModel, TranscriptionOptions,
    TranscriptionResponse, TranscriptionSegment,
};

pub use error::{Error, Result};
