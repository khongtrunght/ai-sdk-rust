use super::{SpeechGenerateOptions, SpeechGenerateResponse};
use crate::{Result, SharedHeaders, SharedProviderOptions};
use async_trait::async_trait;
use std::future::{Future, IntoFuture};
use std::pin::Pin;

/// Builder for speech generation requests.
pub struct SpeechGenerateBuilder<'a, M: SpeechModel + ?Sized> {
    model: &'a M,
    options: SpeechGenerateOptions,
}

impl<'a, M: SpeechModel + ?Sized> SpeechGenerateBuilder<'a, M> {
    pub fn new(model: &'a M, text: impl Into<String>) -> Self {
        Self {
            model,
            options: SpeechGenerateOptions {
                text: text.into(),
                ..Default::default()
            },
        }
    }

    /// The voice to use for speech synthesis.
    pub fn voice(mut self, voice: impl Into<String>) -> Self {
        self.options.voice = Some(voice.into());
        self
    }

    /// The desired output format for the audio.
    pub fn output_format(mut self, output_format: impl Into<String>) -> Self {
        self.options.output_format = Some(output_format.into());
        self
    }

    /// Instructions for the speech generation.
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.options.instructions = Some(instructions.into());
        self
    }

    /// The speed of the speech generation.
    pub fn speed(mut self, speed: f32) -> Self {
        self.options.speed = Some(speed);
        self
    }

    /// The language for speech generation.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.options.language = Some(language.into());
        self
    }

    /// Provider-specific options.
    pub fn provider_options(mut self, provider_options: SharedProviderOptions) -> Self {
        self.options.provider_options = Some(provider_options);
        self
    }

    /// Abort signal for cancelling the operation.
    pub fn abort_signal(mut self, abort_signal: tokio::sync::watch::Receiver<bool>) -> Self {
        self.options.abort_signal = Some(abort_signal);
        self
    }

    /// Custom headers.
    pub fn headers(mut self, headers: SharedHeaders) -> Self {
        self.options.headers = Some(headers);
        self
    }

    /// Send the speech generation request.
    pub async fn send(self) -> Result<SpeechGenerateResponse> {
        self.model.do_generate(self.options).await
    }
}

impl<'a, M: SpeechModel + ?Sized> IntoFuture for SpeechGenerateBuilder<'a, M> {
    type Output = Result<SpeechGenerateResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move { self.model.do_generate(self.options).await })
    }
}

/// Speech model specification version 3.
///
/// A speech model generates speech audio from text input.
#[async_trait]
pub trait SpeechModel: Send + Sync {
    /// The speech model specification version.
    /// This will allow us to evolve the speech model interface and retain backwards compatibility.
    fn specification_version(&self) -> &str {
        "v3"
    }

    /// Name of the provider for logging purposes.
    fn provider(&self) -> &str;

    /// Provider-specific model ID for logging purposes.
    fn model_id(&self) -> &str;

    /// Creates a builder for a speech generation request.
    fn generate(&self, text: impl Into<String>) -> SpeechGenerateBuilder<'_, Self>
    where
        Self: Sized,
    {
        SpeechGenerateBuilder::new(self, text)
    }

    /// Generates speech audio from text.
    ///
    /// Naming: "do" prefix to prevent accidental direct usage of the method by the user.
    async fn do_generate(&self, options: SpeechGenerateOptions) -> Result<SpeechGenerateResponse>;
}

#[async_trait]
impl<T: SpeechModel + ?Sized> SpeechModel for Box<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_generate(&self, options: SpeechGenerateOptions) -> Result<SpeechGenerateResponse> {
        (**self).do_generate(options).await
    }
}

#[async_trait]
impl<T: SpeechModel + ?Sized> SpeechModel for std::sync::Arc<T> {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_generate(&self, options: SpeechGenerateOptions) -> Result<SpeechGenerateResponse> {
        (**self).do_generate(options).await
    }
}

#[async_trait]
impl<T: SpeechModel + ?Sized> SpeechModel for &T {
    fn specification_version(&self) -> &str {
        (**self).specification_version()
    }

    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model_id(&self) -> &str {
        (**self).model_id()
    }

    async fn do_generate(&self, options: SpeechGenerateOptions) -> Result<SpeechGenerateResponse> {
        (**self).do_generate(options).await
    }
}
