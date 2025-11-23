use std::{collections::HashMap, fmt, sync::Arc};

// Define aliases to make the struct readable
pub type UrlFactory = dyn Fn(OpenAIUrlOptions) -> String + Send + Sync;
pub type HeaderFactory = dyn Fn() -> HashMap<String, String> + Send + Sync;
pub type IdGenerator = dyn Fn() -> String + Send + Sync;

/// Configuration for OpenAI API endpoints and authentication.
///
/// This struct encapsulates all necessary configuration for connecting to OpenAI's
/// API endpoints. It uses factory functions for dynamic URL and header generation,
/// enabling flexible endpoint routing and authentication strategies.
///
/// The configuration is model-agnostic and can be shared across multiple model types
/// (chat, embeddings, images, etc.). Each model type uses the same base configuration
/// with type-specific endpoint paths.
///
/// # Fields
/// - **provider**: Identifier for the provider (e.g., "openai.chat", "openai.embedding")
/// - **url**: Factory function that generates the complete API endpoint URL
/// - **headers**: Factory function that generates HTTP headers including authentication
/// - **generate_id**: Optional ID generation function for specific operations
/// - **file_id_prefixes**: Optional list of allowed file ID prefixes for validation
#[derive(Clone)]
pub struct OpenAIConfig {
    /// The provider identifier used for logging and identification.
    /// Format examples: "openai.chat", "openai.embedding", "openai.image"
    pub provider: String,
    /// Factory function that constructs the API endpoint URL.
    ///
    /// This is called for each request with `OpenAIUrlOptions` containing
    /// the model ID and API path, allowing dynamic URL construction.
    /// Example: Returns `https://api.openai.com/v1/chat/completions`
    pub url: Arc<UrlFactory>,
    /// Factory function that generates HTTP headers for API requests.
    ///
    /// This is called for each request to provide fresh headers including:
    /// - Authorization (Bearer token)
    /// - Organization ID (if configured)
    /// - Project ID (if configured)
    /// - Custom application headers
    pub headers: Arc<HeaderFactory>,
    /// Optional factory function to generate unique identifiers.
    ///
    /// Used for generating request IDs, trace IDs, or other identifiers
    /// that may be required by specific OpenAI API features.
    pub generate_id: Option<Arc<IdGenerator>>,
    /// Optional list of valid file ID prefixes.
    ///
    /// Used for validation of file IDs when working with file-based operations.
    /// Each prefix represents an allowed file ID pattern (e.g., "file-").
    pub file_id_prefixes: Option<Vec<String>>,
}

impl OpenAIConfig {
    /// Creates a new OpenAI API configuration with custom URL and header factories.
    ///
    /// This is the primary way to construct `OpenAIConfig`. It accepts factory
    /// functions for both URL construction and header generation, enabling
    /// flexible routing and authentication strategies.
    ///
    /// # Arguments
    /// * `provider` - The provider identifier (e.g., "openai.chat", "openai.embedding")
    /// * `url` - Function that generates the complete API endpoint URL based on
    ///   model ID and path. Should return the full URL including scheme and path.
    /// * `headers` - Function that generates HTTP headers for each request,
    ///   including authentication and any custom headers.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ai_sdk_openai::OpenAIConfig;
    /// use std::collections::HashMap;
    ///
    /// let api_key = "sk-...";
    /// let config = OpenAIConfig::new(
    ///     "openai.chat",
    ///     |opts| format!("https://api.openai.com/v1{}", opts.path),
    ///     {
    ///         let key = api_key.to_string();
    ///         move || {
    ///             let mut headers = HashMap::new();
    ///             headers.insert("Authorization".to_string(), format!("Bearer {}", key));
    ///             headers
    ///         }
    ///     }
    /// );
    /// ```
    pub fn new(
        provider: impl Into<String>,
        url: impl Fn(OpenAIUrlOptions) -> String + Send + Sync + 'static,
        headers: impl Fn() -> HashMap<String, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            provider: provider.into(),
            url: Arc::new(url),
            headers: Arc::new(headers),
            generate_id: None,
            file_id_prefixes: None,
        }
    }

    /// Creates a new OpenAI API configuration from an API key.
    ///
    /// This convenience method constructs a fully functional `OpenAIConfig`
    /// with sensible defaults for connecting to the standard OpenAI API:
    /// - Uses `https://api.openai.com/v1` as the base URL
    /// - Adds Bearer token authentication with the provided API key
    /// - Configures the provider identifier as "openai"
    ///
    /// This is suitable for most use cases. For more advanced configuration
    /// (custom endpoints, organization/project IDs, custom headers), use
    /// `OpenAIProvider::builder()` instead.
    ///
    /// # Arguments
    /// * `api_key` - OpenAI API key for authentication (typically starts with "sk-")
    ///
    /// # Returns
    /// A configured `OpenAIConfig` ready for use with OpenAI models.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ai_sdk_openai::OpenAIConfig;
    ///
    /// let config = OpenAIConfig::from_api_key("sk-...");
    /// // Can now be used to create models
    /// let model = OpenAIChatModel::new("gpt-4o", config);
    /// ```
    pub fn from_api_key(api_key: impl Into<String>) -> Self {
        let api_key = api_key.into();
        Self::new(
            "openai",
            |opts| format!("https://api.openai.com/v1{}", opts.path),
            move || {
                let mut headers = HashMap::new();
                headers.insert("Authorization".to_string(), format!("Bearer {}", api_key));
                headers
            },
        )
    }
}

// Manual Debug implementation is required because Closures don't implement Debug
impl fmt::Debug for OpenAIConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIConfig")
            .field("provider", &self.provider)
            .field("url", &"<closure>")
            .field("headers", &"<closure>")
            .field(
                "generate_id",
                &self.generate_id.as_ref().map(|_| "<closure>"),
            )
            .field("file_id_prefixes", &self.file_id_prefixes)
            .finish()
    }
}

/// Parameters for dynamic URL construction in OpenAI API requests.
///
/// This struct is passed to the URL factory function to enable construction
/// of the complete API endpoint URL. It contains both the model being used
/// and the specific API path being called.
///
/// # Fields
/// - **model_id**: The OpenAI model identifier (e.g., "gpt-4o", "text-embedding-3-small")
/// - **path**: The API endpoint path without the base URL (e.g., "/chat/completions", "/embeddings")
///
/// # Example URL Construction
/// Given `OpenAIUrlOptions { model_id: "gpt-4o", path: "/chat/completions" }`,
/// a typical URL factory would produce: `https://api.openai.com/v1/chat/completions`
#[derive(Debug, Clone)]
pub struct OpenAIUrlOptions {
    /// The OpenAI model identifier for this request.
    /// Used to enable model-specific routing or logging.
    pub model_id: String,
    /// The API endpoint path (without scheme or base domain).
    /// Examples: "/chat/completions", "/embeddings", "/images/generations", "/audio/transcriptions"
    pub path: String,
}
