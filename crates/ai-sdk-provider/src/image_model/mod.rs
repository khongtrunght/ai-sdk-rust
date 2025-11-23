//! Image generation model provider interface and types.
//!
//! This module provides a comprehensive interface for integrating image generation models
//! into applications. It defines the core traits and data structures necessary for generating
//! images from text prompts using various AI provider backends.
//!
//! # Overview
//!
//! The image generation module enables developers to:
//! - Generate images from text descriptions
//! - Configure generation parameters (size, quality, model selection)
//! - Handle provider-specific metadata and responses
//! - Process and retrieve generated image data
//!
//! # Core Types
//!
//! - [`ImageModel`] - The main trait that providers implement to offer image generation services
//! - [`ImageGenerateOptions`] - Configuration parameters for image generation requests
//! - [`ImageGenerateResponse`] - The response structure containing generated images and metadata
//! - [`ImageData`] - Individual image data with format and content information
//! - [`ImageProviderMetadata`] - Provider-specific metadata about the generation process
//! - [`crate::image_model::CallWarning`] - Non-critical warnings or advisories from the provider
//!
//! # Usage Example
//!
//! ```ignore
//! use ai_sdk_provider::image_model::{ImageModel, ImageGenerateOptions};
//!
//! // Obtain an implementation of ImageModel from a provider
//! let model = provider.image_model("dall-e-3");
//!
//! // Configure generation parameters
//! let options = ImageGenerateOptions::default()
//!     .with_prompt("A serene landscape at sunset")
//!     .with_size("1024x1024");
//!
//! // Generate images
//! let response = model.generate(options).await?;
//!
//! // Access generated images
//! for image in response.images() {
//!     println!("Image format: {}", image.format());
//! }
//! ```
//!
//! # Implementation Notes
//!
//! Providers implementing the [`ImageModel`] trait must handle:
//! - Prompt validation and preprocessing
//! - Asynchronous image generation requests
//! - Error handling and provider-specific error mappings
//! - Response streaming or batching as supported by the underlying API
//! - Metadata collection and performance tracking

mod generate_options;
mod generate_response;
mod trait_def;
mod warning;

pub use generate_options::ImageGenerateOptions;
pub use generate_response::{
    ImageData, ImageGenerateResponse, ImageProviderMetadata, ResponseInfo,
};
pub use trait_def::ImageModel;
pub use warning::CallWarning;
