use std::time::Duration;

use nagare::api::{Client, Endpoint, Error as ApiError, RetryConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const BASE_URL: &str = "https://api.deepseek.com";
const TIMEOUT: Duration = Duration::from_secs(30);

pub(super) struct DeepSeekClient {
    client: Client,
    model: &'static str,
    max_tokens: u16,
}

impl DeepSeekClient {
    pub(super) fn new(api_key: &str) -> Result<Self, TeacherError> {
        Self::with_endpoint(api_key, BASE_URL, "deepseek-flash", 300)
    }

    fn with_endpoint(
        api_key: &str,
        base_url: &str,
        model: &'static str,
        max_tokens: u16,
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
            model,
            max_tokens,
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
            model: self.model,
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
            max_tokens: self.max_tokens,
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
    use serde_json::{Value, json};
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_json, body_partial_json, header, method, path},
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

        let client = DeepSeekClient::with_endpoint("test-key", &server.uri(), "deepseek-flash", 300).unwrap();
        let label = client.label(instruction, input).await.unwrap();

        assert_eq!(label.get("pressure_bar"), Some(&json!(2.4)));
    }

    #[tokio::test]
    #[ignore = "sends a paid request to AIMaker"]
    async fn aimaker_live_label() {
        let api_key = std::env::var("AIMAKER_API_KEY").expect("set AIMAKER_API_KEY");
        let client = DeepSeekClient::with_endpoint(
            &api_key,
            "https://api.aimaker.cloud/v1",
            "deepseek-v4.1-flash-abliterated",
            512,
        )
        .unwrap();

        let instruction = r#"Преобразуй заметку техника в JSON. Верни число в барах, например {"pressure_bar":2.4}."#;
        let label = client.label(instruction, "Давление 2,4 бара.").await.unwrap();

        assert_eq!(label.get("pressure_bar").and_then(serde_json::Value::as_f64), Some(2.4));
        println!("{}", serde_json::Value::Object(label));
    }

    const ADDITION_INSTRUCTION: &str =
        r#"Сложи числа и верни JSON с одним целым полем answer. Пример JSON: {"answer":3}."#;
    const ADDITION_EXAMPLES: [(&str, i64); 2] = [("2+2", 4), ("7+8", 15)];

    async fn build_addition_dataset(client: &DeepSeekClient) -> Vec<u8> {
        use crate::{error::AppError, training::batch::build_dataset};

        let inputs = ADDITION_EXAMPLES.map(|(input, _)| input);
        let jsonl = build_dataset(client, ADDITION_INSTRUCTION, &inputs, |label| {
            if label.len() != 1 || label.get("answer").and_then(Value::as_i64).is_none() {
                return Err(AppError::msg("Expected a JSON object with one integer field, answer"));
            }
            Ok(())
        })
        .await
        .unwrap();

        let mut lines = std::str::from_utf8(&jsonl).unwrap().lines();
        for (input, answer) in ADDITION_EXAMPLES {
            let example: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
            let messages = &example["messages"];
            assert_eq!(messages[1], json!({"role": "user", "content": input}));
            assert_eq!(messages[2]["role"], "assistant");

            let content = messages[2]["content"].as_str().unwrap();
            let label: Value = serde_json::from_str(content).unwrap();
            assert_eq!(label, json!({"answer": answer}), "incorrect sum for {input}");
        }
        assert!(lines.next().is_none());

        jsonl
    }

    #[tokio::test]
    async fn builds_addition_dataset() {
        let server = MockServer::start().await;
        for (input, answer) in ADDITION_EXAMPLES {
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .and(body_partial_json(json!({
                    "messages": [
                        {"role": "system", "content": ADDITION_INSTRUCTION},
                        {"role": "user", "content": input}
                    ]
                })))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": json!({"answer": answer}).to_string()}
                    }]
                })))
                .expect(1)
                .mount(&server)
                .await;
        }

        let client = DeepSeekClient::with_endpoint("test-key", &server.uri(), "deepseek-flash", 300).unwrap();
        build_addition_dataset(&client).await;
    }

    #[tokio::test]
    #[ignore = "sends two paid requests to AIMaker"]
    async fn aimaker_live_dataset() {
        use crate::storage::write_atomic;

        let api_key = std::env::var("AIMAKER_API_KEY").expect("set AIMAKER_API_KEY");
        let client = DeepSeekClient::with_endpoint(
            &api_key,
            "https://api.aimaker.cloud/v1",
            "deepseek-v4.1-flash-abliterated",
            512,
        )
        .unwrap();

        let jsonl = build_addition_dataset(&client).await;
        let path = std::env::temp_dir().join(format!("mirai-training-{}", uuid::Uuid::new_v4())).join("train.jsonl");

        write_atomic(&path, &jsonl).unwrap();
        println!("{}", path.display());
    }
}
