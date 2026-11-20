use std::time::Duration;

use nagare::api::{Client, Endpoint, Error as ApiError, RetryConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const BASE_URL: &str = "https://api.deepseek.com";
const TIMEOUT: Duration = Duration::from_secs(30);

pub(super) struct DeepSeekClient {
    client: Client,
}

impl DeepSeekClient {
    pub(super) fn new(api_key: &str) -> Result<Self, TeacherError> {
        Self::with_base_url(api_key, BASE_URL)
    }

    fn with_base_url(
        api_key: &str,
        base_url: &str,
    ) -> Result<Self, TeacherError> {
        let api_key = api_key.trim();
        if api_key.is_empty() {
            return Err(TeacherError::MissingKey);
        }

        let client = Client::builder()
            .base_url(base_url)
            .bearer_token(api_key.to_owned())
            .timeout(TIMEOUT)
            .retry(RetryConfig {
                max_attempts: 1,
                budget: TIMEOUT,
                ..RetryConfig::default()
            })
            .build()?;

        Ok(Self {
            client,
        })
    }

    pub(super) async fn label(
        &self,
        instruction: &str,
        input: &str,
    ) -> Result<Map<String, Value>, TeacherError> {
        if instruction.trim().is_empty() || input.trim().is_empty() {
            return Err(TeacherError::MissingInput);
        }

        let request = CompletionRequest {
            model: "deepseek-flash",
            messages: [
                RequestMessage {
                    role: "system",
                    content: instruction,
                },
                RequestMessage {
                    role: "user",
                    content: input,
                },
            ],
            response_format: Mode {
                kind: "json_object",
            },
            thinking: Mode {
                kind: "disabled",
            },
            max_tokens: 300,
        };

        let response = self.client.call::<CompletionRequest<'_>>(&request).await?;
        let choice = response.choices.into_iter().next().ok_or(TeacherError::InvalidResponse)?;

        if choice.finish_reason != "stop" {
            return Err(TeacherError::Incomplete(choice.finish_reason));
        }

        let content = choice.message.content.ok_or(TeacherError::InvalidLabel)?;
        serde_json::from_str(&content).map_err(|_| TeacherError::InvalidLabel)
    }
}

#[derive(Serialize)]
struct CompletionRequest<'a> {
    model: &'static str,
    messages: [RequestMessage<'a>; 2],
    response_format: Mode,
    thinking: Mode,
    max_tokens: u16,
}

impl Endpoint for CompletionRequest<'_> {
    const PATH: &'static str = "chat/completions";
    type Request = Self;
    type Response = CompletionResponse;
}

#[derive(Serialize)]
struct RequestMessage<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Serialize)]
struct Mode {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Deserialize)]
struct CompletionResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    finish_reason: String,
    message: ResponseMessage,
}

#[derive(Deserialize)]
struct ResponseMessage {
    content: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub(super) enum TeacherError {
    #[error("A DeepSeek API key is required")]
    MissingKey,
    #[error("A teacher instruction and an example are required")]
    MissingInput,
    #[error("DeepSeek returned HTTP {0}")]
    Http(u16),
    #[error("The DeepSeek request timed out")]
    Timeout,
    #[error("The DeepSeek request failed")]
    Network,
    #[error("DeepSeek returned an invalid completion response")]
    InvalidResponse,
    #[error("DeepSeek did not finish the label: {0}")]
    Incomplete(String),
    #[error("DeepSeek did not return a valid JSON object")]
    InvalidLabel,
}

impl From<ApiError> for TeacherError {
    fn from(error: ApiError) -> Self {
        match error {
            ApiError::Http {
                code,
                ..
            } => Self::Http(code.as_u16()),
            ApiError::Timeout => Self::Timeout,
            ApiError::Network(_) => Self::Network,
            ApiError::Decode(_) => Self::InvalidResponse,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_json, header, method, path},
    };

    use super::DeepSeekClient;

    #[tokio::test]
    async fn label_sends_chat_completion_and_decodes_json() {
        let server = MockServer::start().await;
        let instruction = r#"Return JSON like {"pressure_bar":2.4}."#;
        let input = "Давление 2,4 бара.";

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_json(json!({
                "model": "deepseek-flash",
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": input}
                ],
                "response_format": {"type": "json_object"},
                "thinking": {"type": "disabled"},
                "max_tokens": 300
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": r#"{"pressure_bar":2.4}"#}
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = DeepSeekClient::with_base_url("test-key", &server.uri()).unwrap();
        let label = client.label(instruction, input).await.unwrap();

        assert_eq!(label.get("pressure_bar"), Some(&json!(2.4)));
    }
}
