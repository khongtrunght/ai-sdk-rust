//! OpenAI provider implementation for the unified AI SDK.
//!
//! This module provides the `OpenAIProvider` struct which implements the
//! `ProviderV3` trait, enabling uniform creation and management of all OpenAI model types
//! (language models, embeddings, images, speech, and transcription) through a
//! consistent builder-based API.

use ai_sdk_provider::{EmbeddingModel, ImageModel, LanguageModel, ProviderV3, TranscriptionModel};
use std::{collections::HashMap, sync::Arc};

use crate::{
    openai_config::OpenAIConfig, OpenAIChatModel, OpenAIEmbeddingModel, OpenAIImageModel,
    OpenAISpeechModel, OpenAITranscriptionModel,
};

/// OpenAI provider for creating and managing all OpenAI API model instances.
///
/// This provider implements the `ProviderV3` trait, allowing unified access to
/// OpenAI's complete suite of models through model ID lookups. It handles API
/// authentication, configuration management, and HTTP header generation for all
/// supported model types.
///
/// # Supported Model Types
/// - **Language Models**: GPT-4o, GPT-4 Turbo, GPT-4, GPT-3.5 Turbo, o1, o1-mini, o3-mini
/// - **Embedding Models**: text-embedding-3-small, text-embedding-3-large, text-embedding-ada-002
/// - **Image Models**: DALL-E 3, DALL-E 2
/// - **Transcription Models**: Whisper-1
/// - **Speech Models**: TTS-1, TTS-1-HD
///
/// # Configuration
/// The provider supports configuration through:
/// - Environment variables: `OPENAI_API_KEY`, `OPENAI_BASE_URL`
/// - Builder pattern: Use `OpenAIProvider::builder()` for advanced configuration
/// - Organization ID and Project ID for multi-tenant deployments
/// - Custom headers for additional API requirements
///
/// # API Authentication
/// Requests are automatically authenticated using:
/// - Bearer token authorization via `OPENAI_API_KEY` environment variable or constructor
/// - Organization ID header (if configured) for organization-level access
/// - Project ID header (if configured) for project-level access
///
/// # Example with Builder
///
/// ```rust,ignore
/// use ai_sdk_openai::OpenAIProvider;
/// use ai_sdk_provider::ProviderV3;
///
/// let provider = OpenAIProvider::builder()
///     .with_api_key("sk-...")
///     .with_organization("org-...")
///     .with_base_url("https://api.openai.com/v1")
///     .build();
///
/// let gpt4 = provider.language_model("gpt-4o").unwrap();
/// let embedder = provider.text_embedding_model("text-embedding-3-small").unwrap();
/// ```
///
/// # Example with Environment Variables
///
/// ```rust,ignore
/// use ai_sdk_openai::OpenAIProvider;
/// use ai_sdk_provider::ProviderV3;
///
/// // Reads OPENAI_API_KEY from environment
/// let provider = OpenAIProvider::from_env();
/// let model = provider.language_model("gpt-4o").unwrap();
/// ```
pub struct OpenAIProvider {
    settings: OpenAIProviderSettings,
}

#[derive(Default)]
struct OpenAIProviderSettings {
    base_url: String,
    api_key: String,
    organization: Option<String>,
    project: Option<String>,
    headers: HashMap<String, String>,
    name: String,
}

pub struct OpenAIProviderBuilder {
    base_url: Option<String>,
    api_key: Option<String>,
    organization: Option<String>,
    project: Option<String>,
    headers: HashMap<String, String>,
    name: Option<String>,
}

impl Default for OpenAIProviderBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAIProviderBuilder {
    pub fn new() -> Self {
        Self {
            base_url: None,
            api_key: None,
            organization: None,
            project: None,
            headers: HashMap::new(),
            name: None,
        }
    }

    /// Sets the OpenAI API key for authentication.
    ///
    /// This key is required to authenticate requests to the OpenAI API.
    /// If not set explicitly, the builder will attempt to read from the
    /// `OPENAI_API_KEY` environment variable during `build()`.
    ///
    /// # Arguments
    /// * `api_key` - OpenAI API key (typically starts with "sk-")
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Sets the base URL for OpenAI API requests.
    ///
    /// This allows routing requests to a custom endpoint, useful for:
    /// - Using a proxy or reverse proxy
    /// - Testing against a local API server
    /// - Using OpenAI-compatible APIs from other providers
    ///
    /// Defaults to `https://api.openai.com/v1` or the `OPENAI_BASE_URL`
    /// environment variable if neither is specified.
    ///
    /// # Arguments
    /// * `base_url` - Base URL for API endpoints (without trailing slash)
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Sets the organization ID for OpenAI API requests.
    ///
    /// When set, the `OpenAI-Organization` header is added to all requests,
    /// enabling organization-level API management and billing for Enterprise plans.
    /// This is required if your API key belongs to an organization.
    ///
    /// # Arguments
    /// * `organization` - Organization ID from your OpenAI account
    pub fn with_organization(mut self, organization: impl Into<String>) -> Self {
        self.organization = Some(organization.into());
        self
    }

    /// Sets the project ID for OpenAI API requests.
    ///
    /// When set, the `OpenAI-Project` header is added to all requests,
    /// enabling project-level access control and resource management.
    /// Projects allow fine-grained management of API usage and billing.
    ///
    /// # Arguments
    /// * `project` - Project ID from your OpenAI account
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Adds a custom HTTP header to all API requests.
    ///
    /// This allows adding application-specific headers or overriding default headers.
    /// Common use cases:
    /// - Adding custom User-Agent information
    /// - Adding debugging headers
    /// - Adding authentication tokens for upstream proxies
    ///
    /// This method can be called multiple times to add multiple headers.
    ///
    /// # Arguments
    /// * `key` - HTTP header name (e.g., "X-Custom-Header")
    /// * `value` - Header value
    pub fn with_header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(key.into(), value.into());
        self
    }

    /// Sets the provider name used internally by the SDK.
    ///
    /// This name identifies the provider in logs, error messages, and model identification.
    /// Defaults to "openai" if not specified.
    ///
    /// # Arguments
    /// * `name` - Provider identifier (typically "openai")
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Builds the `OpenAIProvider` instance with final configuration.
    ///
    /// This method consumes the builder and performs environment variable lookups
    /// for any fields not explicitly set:
    /// - Missing `api_key` is read from `OPENAI_API_KEY` environment variable
    /// - Missing `base_url` is read from `OPENAI_BASE_URL` environment variable
    /// - Missing `base_url` defaults to `https://api.openai.com/v1`
    ///
    /// # Returns
    /// A configured `OpenAIProvider` ready to create model instances.
    pub fn build(self) -> OpenAIProvider {
        // Resolve API Key
        let api_key = self
            .api_key
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .unwrap_or_default(); // Or panic/log warning if strict validation is required

        // Resolve Base URL
        let base_url = self
            .base_url
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .map(|u| u.trim_end_matches('/').to_string())
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());

        OpenAIProvider {
            settings: OpenAIProviderSettings {
                api_key,
                base_url,
                organization: self.organization,
                project: self.project,
                headers: self.headers,
                name: self.name.unwrap_or_else(|| "openai".to_string()),
            },
        }
    }
}

impl OpenAIProvider {
    /// Creates a new builder for configuring the OpenAI provider.
    ///
    /// Use this to construct a provider with custom settings. The builder
    /// pattern allows for flexible configuration of authentication, endpoints,
    /// and other OpenAI API options.
    ///
    /// # Returns
    ///
    /// A new builder instance with default settings.
    ///
    /// # Example
    /// ```rust,ignore
    /// let provider = OpenAIProvider::builder()
    ///     .with_api_key("sk-...")
    ///     .with_organization("org-...")
    ///     .build();
    /// ```
    pub fn builder() -> OpenAIProviderBuilder {
        OpenAIProviderBuilder::new()
    }

    /// Creates a provider from environment variables.
    ///
    /// Reads configuration from the following environment variables:
    /// - `OPENAI_API_KEY`: Required. The API key for authentication.
    /// - `OPENAI_BASE_URL`: Optional. Defaults to `https://api.openai.com/v1`
    ///
    /// This is the simplest way to set up the provider when credentials
    /// are available in the environment.
    ///
    /// # Returns
    /// A configured `OpenAIProvider` with environment-based settings.
    ///
    /// # Example
    /// ```rust,ignore
    /// // Set OPENAI_API_KEY environment variable first
    /// let provider = OpenAIProvider::from_env();
    /// let model = provider.language_model("gpt-4o").unwrap();
    /// ```
    pub fn from_env() -> Self {
        Self::builder().build()
    }

    /// Creates a provider with a specific API key.
    ///
    /// This is a convenience constructor that sets up the provider with
    /// the provided API key and all default settings.
    ///
    /// # Arguments
    /// * `api_key` - OpenAI API key (typically starts with "sk-")
    ///
    /// # Returns
    /// A configured `OpenAIProvider` ready to create model instances.
    ///
    /// # Example
    /// ```rust,ignore
    /// let provider = OpenAIProvider::new("sk-...");
    /// let model = provider.language_model("gpt-4o").unwrap();
    /// ```
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::builder().with_api_key(api_key).build()
    }

    fn create_chat_model(&self, model_id: &str) -> Option<Arc<dyn LanguageModel>> {
        Some(Arc::new(OpenAIChatModel::new(
            model_id,
            OpenAIConfig::new(
                format!("{}.chat", self.provider_name()),
                // URL Factory
                {
                    let base = self.settings.base_url.clone();
                    move |options| format!("{}/{}", base, options.path.trim_start_matches('/'))
                },
                // Header Factory
                {
                    let headers = self.get_headers();
                    move || headers.clone()
                },
            ),
        )))
    }

    fn provider_name(&self) -> String {
        self.settings.name.clone()
    }

    fn get_headers(&self) -> HashMap<String, String> {
        let mut original_headers = self.settings.headers.clone();

        original_headers.insert(
            "Authorization".to_string(),
            format!("Bearer {}", self.settings.api_key),
        );

        if let Some(org) = &self.settings.organization {
            original_headers.insert("OpenAI-Organization".to_string(), org.clone());
        }

        if let Some(proj) = &self.settings.project {
            original_headers.insert("OpenAI-Project".to_string(), proj.clone());
        }

        original_headers
    }
}

/// Validates if a model ID corresponds to a supported OpenAI language model.
///
/// Recognizes model IDs for:
/// - GPT-4o series: gpt-4o, gpt-4o-mini
/// - GPT-4 series: gpt-4, gpt-4-turbo, gpt-4-vision
/// - GPT-3.5 series: gpt-3.5-turbo
/// - Reasoning models: o1, o1-mini, o1-preview, o3, o3-mini
/// - ChatGPT models: chatgpt-4o-latest
///
/// # Arguments
/// * `model_id` - The OpenAI model identifier to validate
///
/// # Returns
/// `true` if the model ID matches a known language model pattern
fn is_valid_language_model(model_id: &str) -> bool {
    model_id.starts_with("gpt-")
        || model_id.starts_with("o1")
        || model_id.starts_with("o3")
        || model_id.starts_with("o4")
        || model_id.starts_with("chatgpt-")
}

/// Validates if a model ID corresponds to a supported OpenAI embedding model.
///
/// Recognizes model IDs for:
/// - text-embedding-3-large: 3072-dimensional embeddings
/// - text-embedding-3-small: 1536-dimensional embeddings
/// - text-embedding-ada-002: Previous generation model
///
/// # Arguments
/// * `model_id` - The OpenAI model identifier to validate
///
/// # Returns
/// `true` if the model ID matches a known embedding model pattern
fn is_valid_embedding_model(model_id: &str) -> bool {
    model_id.starts_with("text-embedding-")
}

/// Validates if a model ID corresponds to a supported OpenAI image model.
///
/// Recognizes model IDs for:
/// - DALL-E 3: dall-e-3
/// - DALL-E 2: dall-e-2
/// - GPT-4 Vision (when image generation is supported)
///
/// # Arguments
/// * `model_id` - The OpenAI model identifier to validate
///
/// # Returns
/// `true` if the model ID matches a known image model pattern
fn is_valid_image_model(model_id: &str) -> bool {
    model_id.starts_with("dall-e-") || model_id.starts_with("gpt-image-")
}

/// Validates if a model ID corresponds to a supported OpenAI transcription model.
///
/// Recognizes model IDs for:
/// - Whisper-1: General speech-to-text model
/// - Whisper variants with language or format specification
///
/// # Arguments
/// * `model_id` - The OpenAI model identifier to validate
///
/// # Returns
/// `true` if the model ID matches a known transcription model pattern
fn is_valid_transcription_model(model_id: &str) -> bool {
    model_id.contains("whisper") || model_id.contains("transcribe")
}

/// Validates if a model ID corresponds to a supported OpenAI speech model.
///
/// Recognizes model IDs for:
/// - TTS-1: Standard text-to-speech model
/// - TTS-1-HD: High-definition text-to-speech model
/// - ChatGPT-4o Audio: Multi-modal audio support
///
/// # Arguments
/// * `model_id` - The OpenAI model identifier to validate
///
/// # Returns
/// `true` if the model ID matches a known speech model pattern
fn is_valid_speech_model(model_id: &str) -> bool {
    model_id.starts_with("tts-") || model_id == "chatgpt-4o-audio-preview"
}

impl ProviderV3 for OpenAIProvider {
    fn language_model(&self, model_id: &str) -> Option<Arc<dyn LanguageModel>> {
        if !is_valid_language_model(model_id) {
            return None;
        }
        self.create_chat_model(model_id)
    }

    fn text_embedding_model(&self, model_id: &str) -> Option<Arc<dyn EmbeddingModel<String>>> {
        if !is_valid_embedding_model(model_id) {
            return None;
        }
        Some(Arc::new(OpenAIEmbeddingModel::new(
            model_id,
            OpenAIConfig::new(
                format!("{}.embedding", self.provider_name()),
                // URL Factory
                {
                    let base = self.settings.base_url.clone();
                    move |options| format!("{}/{}", base, options.path.trim_start_matches('/'))
                },
                // Header Factory
                {
                    let headers = self.get_headers();
                    move || headers.clone()
                },
            ),
        )))
    }

    fn image_model(&self, model_id: &str) -> Option<Arc<dyn ImageModel>> {
        if !is_valid_image_model(model_id) {
            return None;
        }
        Some(Arc::new(OpenAIImageModel::new(
            model_id,
            OpenAIConfig::new(
                format!("{}.image", self.provider_name()),
                // URL Factory
                {
                    let base = self.settings.base_url.clone();
                    move |options| format!("{}/{}", base, options.path.trim_start_matches('/'))
                },
                // Header Factory
                {
                    let headers = self.get_headers();
                    move || headers.clone()
                },
            ),
        )))
    }

    fn transcription_model(&self, model_id: &str) -> Option<Arc<dyn TranscriptionModel>> {
        if !is_valid_transcription_model(model_id) {
            return None;
        }
        Some(Arc::new(OpenAITranscriptionModel::new(
            model_id,
            OpenAIConfig::new(
                format!("{}.transcription", self.provider_name()),
                // URL Factory
                {
                    let base = self.settings.base_url.clone();
                    move |options| format!("{}/{}", base, options.path.trim_start_matches('/'))
                },
                // Header Factory
                {
                    let headers = self.get_headers();
                    move || headers.clone()
                },
            ),
        )))
    }

    fn speech_model(&self, model_id: &str) -> Option<Arc<dyn ai_sdk_provider::SpeechModel>> {
        if !is_valid_speech_model(model_id) {
            return None;
        }
        Some(Arc::new(OpenAISpeechModel::new(
            model_id,
            OpenAIConfig::new(
                format!("{}.speech", self.provider_name()),
                // URL Factory
                {
                    let base = self.settings.base_url.clone();
                    move |options| format!("{}/{}", base, options.path.trim_start_matches('/'))
                },
                // Header Factory
                {
                    let headers = self.get_headers();
                    move || headers.clone()
                },
            ),
        )))
    }

    // reranking_model uses default implementation (returns None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to construct a provider with a dummy API key for testing.
    /// This avoids relying on environment variables or repeating the builder setup.
    fn test_provider() -> OpenAIProvider {
        OpenAIProvider::builder().with_api_key("test-key").build()
    }

    #[test]
    fn test_provider_creation() {
        let provider = test_provider();

        // Assuming the implementation validates model IDs,
        // or simply returns a configured model for valid-looking strings.
        assert!(provider.language_model("gpt-4").is_some());
        assert!(provider.language_model("gpt-3.5-turbo").is_some());

        // Note: If your implementation is a "pass-through" factory (it accepts any string),
        // this assertion might need to be removed or the implementation needs an allow-list.
        assert!(provider.language_model("invalid-model").is_none());
    }

    #[test]
    fn test_embedding_models() {
        let provider = test_provider();

        assert!(provider
            .text_embedding_model("text-embedding-3-small")
            .is_some());
        assert!(provider
            .text_embedding_model("text-embedding-3-large")
            .is_some());

        assert!(provider.text_embedding_model("invalid-model").is_none());
    }

    #[test]
    fn test_image_models() {
        let provider = test_provider();

        assert!(provider.image_model("dall-e-3").is_some());
        assert!(provider.image_model("dall-e-2").is_some());

        assert!(provider.image_model("invalid-model").is_none());
    }

    #[test]
    fn test_transcription_models() {
        let provider = test_provider();

        assert!(provider.transcription_model("whisper-1").is_some());

        assert!(provider.transcription_model("invalid-model").is_none());
    }

    #[test]
    fn test_speech_models() {
        let provider = test_provider();

        assert!(provider.speech_model("tts-1").is_some());
        assert!(provider.speech_model("tts-1-hd").is_some());

        assert!(provider.speech_model("invalid-model").is_none());
    }

    #[test]
    fn test_specification_version() {
        let provider = test_provider();
        assert_eq!(provider.specification_version(), "v3");
    }
}
