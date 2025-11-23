//! Audio transcription model provider interface and types.
//!
//! This module provides a comprehensive interface for speech-to-text (STT) transcription,
//! enabling applications to convert audio content into text using various AI provider backends.
//! It defines the core traits and data structures for configuring transcription requests and
//! handling detailed transcription results with segment-level information.
//!
//! # Overview
//!
//! The transcription module allows developers to:
//! - Convert audio files or streams to text
//! - Configure language, format, and processing options
//! - Receive detailed transcription results with timing information
//! - Process segment-level transcription data for fine-grained control
//! - Access provider metadata and confidence information
//!
//! # Core Types
//!
//! - [`TranscriptionModel`] - The main trait that providers implement for speech-to-text services
//! - [`TranscriptionOptions`] - Configuration parameters for transcription (language, format, temperature)
//! - [`AudioInput`] - Audio input specification with support for files, URLs, and raw audio data
//! - [`TranscriptionResponse`] - The response structure containing full transcription and detailed segments
//! - [`TranscriptionSegment`] - Individual transcription segments with timing and content information
//! - [`crate::transcription_model::ResponseInfo`] - Response metadata including processing time and provider information
//! - [`crate::transcription_model::RequestInfo`] - Request metadata for tracking and debugging transcription requests
//! - [`crate::transcription_model::CallWarning`] - Non-critical warnings or advisories from the provider
//!
//! # Usage Example
//!
//! ```ignore
//! use ai_sdk_provider::transcription_model::{TranscriptionModel, TranscriptionOptions, AudioInput};
//!
//! // Obtain an implementation of TranscriptionModel from a provider
//! let model = provider.transcription_model("whisper-1");
//!
//! // Create audio input from a file
//! let audio = AudioInput::from_file("/path/to/audio.mp3");
//!
//! // Configure transcription parameters
//! let options = TranscriptionOptions::default()
//!     .with_language("en")
//!     .with_audio(audio);
//!
//! // Transcribe audio
//! let response = model.transcribe(options).await?;
//!
//! // Access full transcription
//! println!("Text: {}", response.text());
//!
//! // Process detailed segments
//! for segment in response.segments() {
//!     println!("Segment: {} - {} ({}ms)",
//!         segment.start_time(),
//!         segment.end_time(),
//!         segment.text()
//!     );
//! }
//! ```
//!
//! # Implementation Notes
//!
//! Providers implementing the [`TranscriptionModel`] trait must handle:
//! - Audio format detection and validation
//! - Multiple input sources (files, URLs, byte arrays)
//! - Language detection and explicit language specification
//! - Asynchronous transcription with optional streaming
//! - Segment boundary detection and timing calculation
//! - Error handling and provider-specific error mappings
//! - Confidence scores and quality metrics when available

mod trait_def;
mod transcribe_options;
mod transcribe_response;
mod warning;

pub use trait_def::TranscriptionModel;
pub use transcribe_options::{AudioInput, TranscriptionOptions};
pub use transcribe_response::{
    RequestInfo, ResponseInfo, TranscriptionResponse, TranscriptionSegment,
};
pub use warning::CallWarning;
