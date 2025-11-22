use super::transcribe_options::{AudioInput, TranscriptionOptions};
use super::transcribe_response::TranscriptionResponse;
use crate::{Result, SharedHeaders, SharedProviderOptions};
use async_trait::async_trait;
use std::future::{Future, IntoFuture};
use std::pin::Pin;

/// Builder for transcription requests.
pub struct TranscribeBuilder<'a, M: TranscriptionModel + ?Sized> {
    model: &'a M,
    options: TranscriptionOptions,
}

impl<'a, M: TranscriptionModel + ?Sized> TranscribeBuilder<'a, M> {
    pub fn new(model: &'a M, audio: AudioInput, media_type: impl Into<String>) -> Self {
        Self {
            model,
            options: TranscriptionOptions {
                audio,
                media_type: media_type.into(),
                ..Default::default()
            },
        }
    }

    /// Provider-specific options.
    pub fn provider_options(mut self, provider_options: SharedProviderOptions) -> Self {
        self.options.provider_options = Some(provider_options);
        self
    }

    /// Custom headers.
    pub fn headers(mut self, headers: SharedHeaders) -> Self {
        self.options.headers = Some(headers);
        self
    }

    /// Send the transcription request.
    pub async fn send(self) -> Result<TranscriptionResponse> {
        self.model.do_generate(self.options).await
    }
}

impl<'a, M: TranscriptionModel + ?Sized> IntoFuture for TranscribeBuilder<'a, M> {
    type Output = Result<TranscriptionResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move { self.model.do_generate(self.options).await })
    }
}

/// Transcription model specification version 3.
///
/// The transcription model interface allows converting audio to text
/// with optional timing information for segments.
#[async_trait]
pub trait TranscriptionModel: Send + Sync {
    /// The specification version that this model implements.
    fn specification_version(&self) -> &str {
        "v3"
    }

    /// Name of the provider for logging purposes.
    fn provider(&self) -> &str;

    /// Provider-specific model ID for logging purposes.
    fn model_id(&self) -> &str;

    /// Creates a builder for a transcription request.
    fn transcribe(
        &self,
        audio: AudioInput,
        media_type: impl Into<String>,
    ) -> TranscribeBuilder<'_, Self>
    where
        Self: Sized,
    {
        TranscribeBuilder::new(self, audio, media_type)
    }

    /// Generates a transcript from audio.
    ///
    /// Naming: "do" prefix to prevent accidental direct usage of the method by the user.
    async fn do_generate(&self, options: TranscriptionOptions) -> Result<TranscriptionResponse>;
}

#[async_trait]
impl<T: TranscriptionModel + ?Sized> TranscriptionModel for Box<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_generate(&self, options: TranscriptionOptions) -> Result<TranscriptionResponse> {
        (**self).do_generate(options).await
    }
}

#[async_trait]
impl<T: TranscriptionModel + ?Sized> TranscriptionModel for std::sync::Arc<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_generate(&self, options: TranscriptionOptions) -> Result<TranscriptionResponse> {
        (**self).do_generate(options).await
    }
}

#[async_trait]
impl<T: TranscriptionModel + ?Sized> TranscriptionModel for &T {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_generate(&self, options: TranscriptionOptions) -> Result<TranscriptionResponse> {
        (**self).do_generate(options).await
    }
}
