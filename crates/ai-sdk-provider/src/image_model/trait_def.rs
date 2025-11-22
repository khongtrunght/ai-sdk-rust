use super::*;
use crate::{Result, SharedHeaders, SharedProviderOptions};
use async_trait::async_trait;
use std::future::{Future, IntoFuture};
use std::pin::Pin;

/// Builder for image generation requests.
pub struct ImageGenerateBuilder<'a, M: ImageModel + ?Sized> {
    model: &'a M,
    options: ImageGenerateOptions,
}

impl<'a, M: ImageModel + ?Sized> ImageGenerateBuilder<'a, M> {
    pub fn new(model: &'a M, prompt: impl Into<String>) -> Self {
        Self {
            model,
            options: ImageGenerateOptions {
                prompt: prompt.into(),
                n: None,
                size: None,
                aspect_ratio: None,
                seed: None,
                provider_options: None,
                headers: None,
            },
        }
    }

    /// Number of images to generate
    pub fn n(mut self, n: usize) -> Self {
        self.options.n = Some(n);
        self
    }

    /// Size of the images to generate (e.g. "1024x1024")
    pub fn size(mut self, size: impl Into<String>) -> Self {
        self.options.size = Some(size.into());
        self
    }

    /// Aspect ratio of the images to generate (e.g. "16:9")
    pub fn aspect_ratio(mut self, aspect_ratio: impl Into<String>) -> Self {
        self.options.aspect_ratio = Some(aspect_ratio.into());
        self
    }

    /// Seed for the image generation
    pub fn seed(mut self, seed: i64) -> Self {
        self.options.seed = Some(seed);
        self
    }

    /// Provider-specific options
    pub fn provider_options(mut self, provider_options: SharedProviderOptions) -> Self {
        self.options.provider_options = Some(provider_options);
        self
    }

    /// Custom headers
    pub fn headers(mut self, headers: SharedHeaders) -> Self {
        self.options.headers = Some(headers);
        self
    }

    /// Send the image generation request
    pub async fn send(self) -> Result<ImageGenerateResponse> {
        self.model.do_generate(self.options).await
    }
}

impl<'a, M: ImageModel + ?Sized> IntoFuture for ImageGenerateBuilder<'a, M> {
    type Output = Result<ImageGenerateResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move { self.model.do_generate(self.options).await })
    }
}

/// Image generation model specification version 3.
///
/// The image model must specify which image model interface
/// version it implements. This will allow us to evolve the image
/// model interface and retain backwards compatibility.
#[async_trait]
pub trait ImageModel: Send + Sync {
    /// Specification version (always "v3")
    fn specification_version(&self) -> &str {
        "v3"
    }

    /// Name of the provider for logging purposes (e.g., "openai")
    fn provider(&self) -> &str;

    /// Provider-specific model ID for logging purposes (e.g., "dall-e-3")
    fn model_id(&self) -> &str;

    /// Limit of how many images can be generated in a single API call.
    ///
    /// Returns None for models that do not have a limit.
    async fn max_images_per_call(&self) -> Option<usize>;

    /// Creates a builder for an image generation request.
    fn generate(&self, prompt: impl Into<String>) -> ImageGenerateBuilder<'_, Self>
    where
        Self: Sized,
    {
        ImageGenerateBuilder::new(self, prompt)
    }

    /// Generates an array of images.
    ///
    /// Naming: "do" prefix to prevent accidental direct usage of the method by the user.
    async fn do_generate(&self, options: ImageGenerateOptions) -> Result<ImageGenerateResponse>;
}

#[async_trait]
impl<T: ImageModel + ?Sized> ImageModel for Box<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn max_images_per_call(&self) -> Option<usize> {
        (**self).max_images_per_call().await
    }

    async fn do_generate(&self, options: ImageGenerateOptions) -> Result<ImageGenerateResponse> {
        (**self).do_generate(options).await
    }
}

#[async_trait]
impl<T: ImageModel + ?Sized> ImageModel for std::sync::Arc<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn max_images_per_call(&self) -> Option<usize> {
        (**self).max_images_per_call().await
    }

    async fn do_generate(&self, options: ImageGenerateOptions) -> Result<ImageGenerateResponse> {
        (**self).do_generate(options).await
    }
}

#[async_trait]
impl<T: ImageModel + ?Sized> ImageModel for &T {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn max_images_per_call(&self) -> Option<usize> {
        (**self).max_images_per_call().await
    }

    async fn do_generate(&self, options: ImageGenerateOptions) -> Result<ImageGenerateResponse> {
        (**self).do_generate(options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyImageModel;

    #[async_trait]
    impl ImageModel for DummyImageModel {
        fn provider(&self) -> &str {
            "test"
        }

        fn model_id(&self) -> &str {
            "dummy"
        }

        async fn max_images_per_call(&self) -> Option<usize> {
            Some(1)
        }

        async fn do_generate(
            &self,
            _options: ImageGenerateOptions,
        ) -> Result<ImageGenerateResponse> {
            Ok(ImageGenerateResponse {
                images: vec![ImageData::Base64("test".to_string())],
                warnings: vec![],
                provider_metadata: None,
                response: ResponseInfo {
                    timestamp: std::time::SystemTime::now(),
                    model_id: "dummy".to_string(),
                    headers: None,
                },
            })
        }
    }

    #[tokio::test]
    async fn test_image_model_trait() {
        let model = DummyImageModel;
        assert_eq!(model.provider(), "test");
        assert_eq!(model.model_id(), "dummy");
        assert_eq!(model.specification_version(), "v3");
        assert_eq!(model.max_images_per_call().await, Some(1));

        // Test builder
        let res = model.generate("test prompt").n(1).await;
        assert!(res.is_ok());
    }
}
