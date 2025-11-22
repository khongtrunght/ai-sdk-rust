use ai_sdk_openai::*;
use ai_sdk_provider::language_model::{Message, UserContentPart};
use ai_sdk_provider::*;

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let api_key = std::env::var("OPENAI_API_KEY")
        .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

    let provider = OpenAIProvider::builder().with_api_key(api_key).build();
    let model = provider.language_model("gpt-4").unwrap();

    let messages = vec![
        Message::System {
            content: "You are a helpful assistant.".into(),
        },
        Message::User {
            content: vec![UserContentPart::Text {
                text: "What is Rust?".into(),
            }],
        },
    ];

    println!("Generating response...");
    let response = model
        .generate(messages)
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
