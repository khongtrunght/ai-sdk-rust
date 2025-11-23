//! Speech synthesis model provider interface and types.
//!
//! This module provides a comprehensive interface for text-to-speech (TTS) synthesis,
//! enabling applications to convert written text into natural-sounding audio using various
//! AI provider backends. It defines the core traits and data structures for configuring
//! and executing speech generation requests.
//!
//! # Overview
//!
//! The speech synthesis module allows developers to:
//! - Convert text to natural-sounding audio
//! - Configure voice selection, speed, and audio format parameters
//! - Access provider-specific metadata and performance metrics
//! - Handle audio data in various formats
//!
//! # Core Types
//!
//! - [`SpeechModel`] - The main trait that providers implement for text-to-speech services
//! - [`SpeechGenerateOptions`] - Configuration parameters for speech generation (voice, speed, format)
//! - [`SpeechGenerateResponse`] - The response structure containing generated audio and metadata
//! - [`AudioData`] - Audio data with format information and raw content
//! - [`crate::speech_model::ResponseInfo`] - Response metadata including timing and provider information
//! - [`crate::speech_model::RequestInfo`] - Request metadata for tracking and debugging
//! - [`crate::speech_model::CallWarning`] - Non-critical warnings or advisories from the provider
//!
//! # Usage Example
//!
//! ```ignore
//! use ai_sdk_provider::speech_model::{SpeechModel, SpeechGenerateOptions};
//!
//! // Obtain an implementation of SpeechModel from a provider
//! let model = provider.speech_model("tts-1");
//!
//! // Configure speech generation parameters
//! let options = SpeechGenerateOptions::default()
//!     .with_text("Hello, this is a text-to-speech example.")
//!     .with_voice("nova")
//!     .with_speed(1.0);
//!
//! // Generate speech
//! let response = model.generate(options).await?;
//!
//! // Access the audio data
//! let audio = response.audio();
//! println!("Audio format: {}", audio.format());
//! ```
//!
//! # Implementation Notes
//!
//! Providers implementing the [`SpeechModel`] trait must handle:
//! - Text validation and preprocessing
//! - Voice and language selection
//! - Audio format conversion and encoding
//! - Asynchronous audio generation with streaming support
//! - Error handling and provider-specific error mappings
//! - Response metadata collection for performance tracking

mod generate_options;
mod generate_response;
mod trait_def;
mod warning;

pub use generate_options::SpeechGenerateOptions;
pub use generate_response::{AudioData, RequestInfo, ResponseInfo, SpeechGenerateResponse};
pub use trait_def::SpeechModel;
pub use warning::CallWarning;
