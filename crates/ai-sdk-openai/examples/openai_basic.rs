use ai_sdk_openai::*;
use ai_sdk_provider::*;
use serde_json::json;

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let api_key = std::env::var("OPENAI_API_KEY")
        .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

    let provider = OpenAIProvider::builder().with_api_key(api_key).build();
    let model = provider.language_model("gpt-4").unwrap();

    println!("Generating response...");
    let response = model
        .generate(json!(
            [
            {
                "role": "system",
                "content": "You are a helpful assistant",
            },
            {
                "role": "user",
                "content": "What is Rust?"
            }
            ]
        ))
        .temperature(0.7)
        .max_tokens(100)
        .await?;

    println!("Finish reason: {:?}", response.finish_reason);
    println!("Usage: {:?}", response.usage);

    for content in &response.content {
        if let Content::Text(text) = content {
            println!("\nResponse:\n{}", text.text);
        }
    }

    Ok(())
}
