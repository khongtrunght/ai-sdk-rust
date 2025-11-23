/// A convenience alias for `Result` where the error type is hard coded to [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// A boxed error type for use in the SDK.
pub type Error = Box<dyn std::error::Error + Send + Sync + 'static>;
