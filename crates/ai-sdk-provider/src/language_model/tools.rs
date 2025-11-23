use crate::SharedProviderOptions;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonSchema;

/// Specifies the strategy for tool invocation by the language model.
///
/// Use this to control when and whether the model should call tools in its response.
/// This provides fine-grained control over tool usage behavior in different scenarios.
///
/// # Variants
///
/// * `Auto` - Model decides whether and when to call tools based on the conversation context.
///   This is the most flexible approach and recommended for general use.
///
/// * `None` - Model will not call any tools, even if tools are provided. The response
///   will not contain any ToolCall parts. Useful when you want text-only responses.
///
/// * `Required` - Model must call at least one tool in its response. Useful when you
///   specifically need the model to invoke a tool to complete the task.
///
/// * `Tool` - Model must call a specific tool by name. Constrains the model to invoke
///   only the named tool. Useful for guided workflows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ToolChoice {
    /// Model decides whether and when to call tools based on context
    Auto,
    /// Model will not call any tools, even if tools are provided
    None,
    /// Model must call at least one tool in its response
    Required,
    /// Model must call a specific tool by name
    Tool {
        /// The name of the specific tool the model must call
        tool_name: String,
    },
}

/// Definition of a function tool available to the language model.
///
/// A function tool allows the language model to call a custom function with specified
/// input parameters. The tool definition includes a JSON schema that describes the
/// function's input, which helps the model understand what parameters are available.
///
/// # Fields
///
/// * `name` - Unique identifier for the tool. The model uses this name when calling
///   the tool, so choose clear, descriptive names.
///
/// * `description` - Human-readable explanation of what the tool does and when to use it.
///   A good description helps the model understand when to invoke the tool.
///
/// * `input_schema` - JSON Schema describing the input parameters. This should define
///   the structure of arguments the model should provide when calling the tool.
///   Example: `{"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}`
///
/// * `provider_options` - Optional provider-specific configuration for this tool.
///
/// # Examples
///
/// A weather tool might have:
/// - `name`: "get_weather"
/// - `description`: "Get current weather for a location"
/// - `input_schema`: A schema with a required "location" string parameter
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FunctionTool {
    /// Unique name identifying this tool for invocation by the model
    pub name: String,

    /// Description explaining what the tool does and when to use it
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// JSON Schema defining the structure and types of input parameters
    pub input_schema: JsonSchema,

    /// Optional provider-specific configuration for this tool
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_options: Option<SharedProviderOptions>,
}

/// A tool provided and managed by the language model provider.
///
/// Some providers offer built-in tools that are pre-configured and managed by them,
/// such as code interpreters, search tools, or other integrated capabilities.
/// These tools don't require a JSON schema definition as they're handled internally
/// by the provider.
///
/// # Fields
///
/// * `id` - Provider identifier following the pattern `provider.tool-name`
///   (e.g., "openai.code-interpreter", "anthropic.web-search")
///
/// * `name` - Human-readable name of the tool for display and reference
///
/// * `args` - Configuration arguments specific to this provider tool instance
///
/// # Examples
///
/// OpenAI's code interpreter:
/// - `id`: "openai.code-interpreter"
/// - `name`: "Code Interpreter"
/// - `args`: Tool-specific configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderDefinedTool {
    /// Provider identifier in format `provider.tool-name`
    pub id: String,
    /// Human-readable name of the provider tool
    pub name: String,
    /// Configuration arguments for the provider tool
    pub args: serde_json::Map<String, serde_json::Value>,
}

/// Represents either a custom function tool or a provider-defined built-in tool.
///
/// Tools enable language models to call external functions or use provider-managed
/// capabilities. This enum encompasses both application-defined function tools and
/// provider-native tools like code interpreters.
///
/// # Variants
///
/// * `Function` - A custom tool defined by your application. You are responsible for
///   implementing the actual function logic when the model calls it.
///
/// * `ProviderDefined` - A built-in tool provided and managed by the language model provider.
///   The provider handles execution internally.
///
/// # Usage
///
/// Include tools in a request's CallOptions to enable the model to call them.
/// The model will analyze the tool definitions and decide when and how to invoke them
/// based on the conversation context and the ToolChoice strategy you specify.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Tool {
    /// A function tool defined by the application
    Function(FunctionTool),
    /// A built-in tool provided by the language model provider
    ProviderDefined(ProviderDefinedTool),
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_tool_choice_auto() {
        let choice = ToolChoice::Auto;
        let json = serde_json::to_value(&choice).unwrap();
        assert_eq!(json["type"], "auto");
    }

    #[test]
    fn test_tool_choice_tool() {
        let choice = ToolChoice::Tool {
            tool_name: "search".into(),
        };
        let json = serde_json::to_value(&choice).unwrap();
        assert_eq!(json["type"], "tool");
        assert_eq!(json["tool_name"], "search");
    }

    #[test]
    fn test_function_tool() {
        let tool = FunctionTool {
            name: "get_weather".into(),
            description: Some("Get weather info".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                }
            }),
            provider_options: None,
        };
        let json = serde_json::to_value(&tool).unwrap();
        assert_eq!(json["name"], "get_weather");
        assert_eq!(json["inputSchema"]["type"], "object");
    }
}
