use super::content::*;
use crate::Error;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::ops::{Deref, DerefMut};

/// A strictly typed Prompt container.
/// This wraps Vec<Message> to allow for flexible conversion traits.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Prompt(Vec<Message>);

impl Prompt {
    /// Create a new empty prompt
    pub fn new() -> Self {
        Self(Vec::new())
    }

    /// Create from a single message
    pub fn from_message(message: Message) -> Self {
        Self(vec![message])
    }
}

// 1. Enable standard "Vec" methods (len, push, iter) via Deref
// This makes the struct behave like a Vec for the user!
impl Deref for Prompt {
    type Target = Vec<Message>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Prompt {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

// 2. Allow creating a Prompt from a String (assumes User role)
impl From<String> for Prompt {
    fn from(s: String) -> Self {
        Prompt(vec![Message::User {
            content: vec![UserContentPart::Text { text: s }],
        }])
    }
}

impl From<&str> for Prompt {
    fn from(s: &str) -> Self {
        Prompt::from(s.to_string())
    }
}

// 3. Allow creating a Prompt from a raw Vec<Message>
impl From<Vec<Message>> for Prompt {
    fn from(v: Vec<Message>) -> Self {
        Prompt(v)
    }
}

// 4. Allow creating a Prompt from a single Message
impl From<Message> for Prompt {
    fn from(m: Message) -> Self {
        Prompt(vec![m])
    }
}

// 5. Allow creating a Prompt from serde_json::Value (The flexible part)
impl TryFrom<Value> for Prompt {
    type Error = Error;

    fn try_from(value: Value) -> std::result::Result<Self, Self::Error> {
        match value {
            // Case 1: Simple String -> User Message
            Value::String(s) => Ok(Prompt::from(s)),

            // Case 2: Array of Objects -> Vec<Message>
            Value::Array(arr) => {
                // Assumes your Message struct derives Deserialize
                let messages: Vec<Message> = serde_json::from_value(Value::Array(arr))
                    .map_err(|e| format!("Invalid prompt array: {}", e))?;
                Ok(Prompt(messages))
            }

            // Case 3: Single Object -> Single Message
            Value::Object(obj) => {
                let message: Message = serde_json::from_value(Value::Object(obj))
                    .map_err(|e| format!("Invalid prompt object: {}", e))?;
                Ok(Prompt(vec![message]))
            }

            _ => Err("JSON must be a string, object, or array of messages".into()),
        }
    }
}

/// Custom deserializer for user content that accepts both string and array
fn deserialize_user_content<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<UserContentPart>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    match value {
        Value::String(s) => Ok(vec![UserContentPart::Text { text: s }]),
        Value::Array(arr) => {
            serde_json::from_value(Value::Array(arr)).map_err(serde::de::Error::custom)
        }
        _ => Err(serde::de::Error::custom(
            "User content must be a string or an array of content parts",
        )),
    }
}

/// A message in the conversation
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    /// System message providing instructions
    System {
        /// The system message content
        content: String,
    },
    /// User message from the human
    User {
        /// The user message content parts
        #[serde(deserialize_with = "deserialize_user_content")]
        content: Vec<UserContentPart>,
    },
    /// Assistant message from the AI
    Assistant {
        /// The assistant message content parts
        content: Vec<AssistantContentPart>,
    },
    /// Tool message containing tool execution results
    Tool {
        /// The tool result content parts
        content: Vec<ToolResultPart>,
    },
}

/// File data representation supporting both binary data and URLs
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FileData {
    /// Binary file data
    Binary(Vec<u8>),
    /// URL pointing to a file
    Url(String),
}

/// Content part in a user message
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum UserContentPart {
    /// Text content part
    Text {
        /// The text content
        text: String,
    },
    /// File content part (images, audio, etc.)
    File {
        /// File data (binary or URL)
        data: FileData,
        /// MIME type of the file
        media_type: String,
    },
}

/// Content part in an assistant message
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum AssistantContentPart {
    /// Text content part
    Text(TextPart),
    /// Reasoning content part (for reasoning models like o1)
    Reasoning(ReasoningPart),
    /// File content part
    File(FilePart),
    /// Tool call content part
    ToolCall(ToolCallPart),
    /// Tool result content part
    ToolResult(ToolResultPart),
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_message_system() {
        let msg = Message::System {
            content: "You are helpful".into(),
        };
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(json["role"], "system");
        assert_eq!(json["content"], "You are helpful");
    }

    #[test]
    fn test_message_user() {
        let msg = Message::User {
            content: vec![UserContentPart::Text {
                text: "Hello".into(),
            }],
        };
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(json["role"], "user");
        assert_eq!(json["content"][0]["type"], "text");
    }

    #[test]
    fn test_user_content_file_binary() {
        let part = UserContentPart::File {
            data: FileData::Binary(vec![1, 2, 3]),
            media_type: "image/png".into(),
        };
        let json = serde_json::to_value(&part).unwrap();
        assert_eq!(json["type"], "file");
        assert_eq!(json["media_type"], "image/png");
    }

    #[test]
    fn test_user_content_file_url() {
        let part = UserContentPart::File {
            data: FileData::Url("https://example.com/image.jpg".into()),
            media_type: "image/jpeg".into(),
        };
        let json = serde_json::to_value(&part).unwrap();
        assert_eq!(json["type"], "file");
        assert_eq!(json["media_type"], "image/jpeg");
    }

    #[test]
    fn test_prompt_struct() {
        let mut prompt = Prompt::new();
        assert!(prompt.is_empty());

        prompt.push(Message::System {
            content: "test".into(),
        });
        assert_eq!(prompt.len(), 1);
    }

    #[test]
    fn test_prompt_from_string() {
        let prompt: Prompt = "Hello".into();
        assert_eq!(prompt.len(), 1);
        match &prompt[0] {
            Message::User { content } => match &content[0] {
                UserContentPart::Text { text } => assert_eq!(text, "Hello"),
                _ => panic!("Expected text content"),
            },
            _ => panic!("Expected user message"),
        }
    }

    #[test]
    fn test_prompt_from_vec() {
        let v = vec![Message::System {
            content: "s".into(),
        }];
        let prompt: Prompt = v.into();
        assert_eq!(prompt.len(), 1);
    }

    #[test]
    fn test_try_from_json_string() {
        let json = json!("Hello world");
        let prompt: Prompt = json.try_into().unwrap();
        assert_eq!(prompt.len(), 1);
        match &prompt[0] {
            Message::User { content } => match &content[0] {
                UserContentPart::Text { text } => assert_eq!(text, "Hello world"),
                _ => panic!("Expected text content"),
            },
            _ => panic!("Expected user message"),
        }
    }

    #[test]
    fn test_try_from_json_object() {
        let json = json!({
            "role": "system",
            "content": "You are helpful"
        });
        let prompt: Prompt = json.try_into().unwrap();
        assert_eq!(prompt.len(), 1);
        match &prompt[0] {
            Message::System { content } => assert_eq!(content, "You are helpful"),
            _ => panic!("Expected system message"),
        }
    }

    #[test]
    fn test_try_from_json_array() {
        let json = json!([
            {
                "role": "system",
                "content": "System"
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "User"
                    }
                ]
            }
        ]);
        let prompt: Prompt = json.try_into().unwrap();
        assert_eq!(prompt.len(), 2);
    }

    #[test]
    fn test_try_from_invalid_json() {
        let json = json!(123); // Invalid type
        let result: Result<Prompt, _> = json.try_into();
        assert!(result.is_err());
    }

    #[test]
    fn test_message_user_string_content() {
        let json = json!({
            "role": "user",
            "content": "Hello world"
        });
        let msg: Message = serde_json::from_value(json).unwrap();
        match msg {
            Message::User { content } => {
                assert_eq!(content.len(), 1);
                match &content[0] {
                    UserContentPart::Text { text } => assert_eq!(text, "Hello world"),
                    _ => panic!("Expected text content"),
                }
            }
            _ => panic!("Expected user message"),
        }
    }

    #[test]
    fn test_message_user_array_content() {
        let json = json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "Hello" },
                { "type": "text", "text": "World" }
            ]
        });
        let msg: Message = serde_json::from_value(json).unwrap();
        match msg {
            Message::User { content } => {
                assert_eq!(content.len(), 2);
            }
            _ => panic!("Expected user message"),
        }
    }
}
