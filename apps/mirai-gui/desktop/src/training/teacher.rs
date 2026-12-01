use std::time::Duration;

use reqwest::{
    Client, Url,
    header::{AUTHORIZATION, HeaderMap, HeaderValue},
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TeacherApi {
    ChatCompletions,
    AnthropicMessages,
    Responses,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TeacherConfig {
    api: TeacherApi,
    base_url: String,
    model: String,
    #[serde(default = "default_max_output_tokens")]
    max_output_tokens: u32,
    #[serde(default)]
    disable_chat_thinking: bool,
}

fn default_max_output_tokens() -> u32 {
    4096
}

pub(super) struct TeacherClient {
    client: Client,
    endpoint: Url,
    api: TeacherApi,
    model: String,
    max_output_tokens: u32,
    disable_chat_thinking: bool,
}

impl TeacherClient {
    pub(super) fn new(
        api_key: &str,
        config: TeacherConfig,
    ) -> Result<Self, TeacherError> {
        let api_key = api_key.trim();
        if api_key.is_empty() {
            return Err(TeacherError::MissingKey);
        }
        let model = config.model.trim();
        if model.is_empty() || config.max_output_tokens == 0 {
            return Err(TeacherError::InvalidModelConfig);
        }

        let mut endpoint = Url::parse(config.base_url.trim()).map_err(|_| TeacherError::InvalidUrl)?;
        if !matches!(endpoint.scheme(), "http" | "https")
            || !endpoint.has_host()
            || !endpoint.username().is_empty()
            || endpoint.password().is_some()
            || endpoint.fragment().is_some()
        {
            return Err(TeacherError::InvalidUrl);
        }
        let path = endpoint.path().trim_end_matches('/');
        let route = config.api.path();
        let path = if path.ends_with(route) {
            path.to_owned()
        } else {
            format!("{path}{route}")
        };
        endpoint.set_path(&path);

        let mut token = HeaderValue::from_str(&format!("Bearer {api_key}")).map_err(|_| TeacherError::InvalidKey)?;
        token.set_sensitive(true);
        let mut headers = HeaderMap::new();
        headers.insert(AUTHORIZATION, token);
        if matches!(config.api, TeacherApi::AnthropicMessages) {
            headers.insert("anthropic-version", HeaderValue::from_static("2026-10-21"));
        }

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(120))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()?;

        Ok(Self {
            client,
            endpoint,
            api: config.api,
            model: model.to_owned(),
            max_output_tokens: config.max_output_tokens,
            disable_chat_thinking: config.disable_chat_thinking,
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

        let response = self.client.post(self.endpoint.clone()).json(&self.request(instruction, input)).send().await?;
        if !response.status().is_success() {
            return Err(TeacherError::Http(response.status().as_u16()));
        }

        let response: Value = response.json().await?;
        let text = self.api.answer_text(&response)?;
        let text = text.trim();
        let text = text
            .strip_prefix("```json")
            .or_else(|| text.strip_prefix("```"))
            .and_then(|inner| inner.strip_suffix("```"))
            .unwrap_or(text);

        serde_json::from_str(text).map_err(|_| TeacherError::InvalidLabel)
    }

    fn request(
        &self,
        instruction: &str,
        input: &str,
    ) -> Value {
        match self.api {
            TeacherApi::ChatCompletions => {
                let mut request = json!({
                    "model": self.model,
                    "max_tokens": self.max_output_tokens,
                    "messages": [
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": input}
                    ],
                    "response_format": {"type": "json_object"}
                });
                if self.disable_chat_thinking {
                    request["thinking"] = json!({"type": "disabled"});
                }
                request
            },
            TeacherApi::AnthropicMessages => json!({
                "model": self.model,
                "max_tokens": self.max_output_tokens,
                "system": instruction,
                "messages": [{"role": "user", "content": input}]
            }),
            TeacherApi::Responses => json!({
                "model": self.model,
                "max_output_tokens": self.max_output_tokens,
                "instructions": instruction,
                "input": input,
                "text": {"format": {"type": "json_object"}},
                "store": false
            }),
        }
    }
}

impl TeacherApi {
    fn path(self) -> &'static str {
        match self {
            Self::ChatCompletions => "/chat/completions",
            Self::AnthropicMessages => "/messages",
            Self::Responses => "/responses",
        }
    }

    fn answer_text(
        self,
        response: &Value,
    ) -> Result<String, TeacherError> {
        match self {
            Self::ChatCompletions => {
                let choice = &response["choices"][0];
                require_finished(&choice["finish_reason"], "stop")?;
                let message = &choice["message"];
                if message["refusal"].as_str().is_some_and(|text| !text.is_empty()) {
                    return Err(TeacherError::Refused);
                }
                message["content"].as_str().map(str::to_owned).ok_or(TeacherError::InvalidResponse)
            },
            Self::AnthropicMessages => {
                require_finished(&response["stop_reason"], "end_turn")?;
                let content = response["content"].as_array().ok_or(TeacherError::InvalidResponse)?;
                collect_text(content.iter(), "text")
            },
            Self::Responses => {
                require_finished(&response["status"], "completed")?;
                let output = response["output"].as_array().ok_or(TeacherError::InvalidResponse)?;
                let content = output
                    .iter()
                    .filter(|item| item["type"] == "message" && item["phase"] != "commentary")
                    .flat_map(|item| item["content"].as_array().into_iter().flatten());
                collect_text(content, "output_text")
            },
        }
    }
}

fn require_finished(
    status: &Value,
    expected: &str,
) -> Result<(), TeacherError> {
    let status = status.as_str().ok_or(TeacherError::InvalidResponse)?;
    match status {
        status if status == expected => Ok(()),
        "refusal" | "content_filter" => Err(TeacherError::Refused),
        _ => Err(TeacherError::Incomplete(status.to_owned())),
    }
}

fn collect_text<'a>(
    blocks: impl Iterator<Item = &'a Value>,
    text_type: &str,
) -> Result<String, TeacherError> {
    let mut text = String::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("refusal") => return Err(TeacherError::Refused),
            Some(kind) if kind == text_type => {
                text.push_str(block["text"].as_str().ok_or(TeacherError::InvalidResponse)?);
            },
            _ => {},
        }
    }
    Ok(text)
}

#[derive(Debug, thiserror::Error)]
pub(super) enum TeacherError {
    #[error("A teacher API key is required")]
    MissingKey,
    #[error("The teacher API key contains an invalid header value")]
    InvalidKey,
    #[error("A valid teacher HTTP or HTTPS API base URL is required")]
    InvalidUrl,
    #[error("A teacher model and a positive output token limit are required")]
    InvalidModelConfig,
    #[error("A teacher instruction and an example are required")]
    MissingInput,
    #[error("The teacher API returned HTTP {0}")]
    Http(u16),
    #[error("The teacher request timed out")]
    Timeout,
    #[error("The teacher request failed")]
    Network,
    #[error("The teacher returned an invalid API response")]
    InvalidResponse,
    #[error("The teacher did not finish the label: {0}")]
    Incomplete(String),
    #[error("The teacher refused to produce a label")]
    Refused,
    #[error("The teacher did not return a valid JSON object")]
    InvalidLabel,
}

impl From<reqwest::Error> for TeacherError {
    fn from(error: reqwest::Error) -> Self {
        if error.is_timeout() {
            Self::Timeout
        } else if error.is_decode() {
            Self::InvalidResponse
        } else {
            Self::Network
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

    use super::{TeacherApi, TeacherClient, TeacherConfig};

    fn chat_config(
        base_url: &str,
        model: &str,
    ) -> TeacherConfig {
        TeacherConfig {
            api: TeacherApi::ChatCompletions,
            base_url: base_url.to_owned(),
            model: model.to_owned(),
            max_output_tokens: 300,
            disable_chat_thinking: false,
        }
    }

    fn aimaker_client() -> TeacherClient {
        let api_key = std::env::var("AIMAKER_API_KEY").expect("set AIMAKER_API_KEY");
        let config = TeacherConfig {
            disable_chat_thinking: true,
            max_output_tokens: 512,
            ..chat_config("https://api.aimaker.cloud/v1", "deepseek-v4.1-flash-abliterated")
        };
        TeacherClient::new(&api_key, config).unwrap()
    }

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

        let config = TeacherConfig {
            disable_chat_thinking: true,
            ..chat_config(&server.uri(), "deepseek-flash")
        };
        let client = TeacherClient::new("test-key", config).unwrap();
        let label = client.label(instruction, input).await.unwrap();

        assert_eq!(label.get("pressure_bar"), Some(&json!(2.4)));
    }

    #[tokio::test]
    #[ignore = "sends a paid request to AIMaker"]
    async fn aimaker_live_label() {
        let client = aimaker_client();

        let instruction = r#"Преобразуй заметку техника в JSON. Верни число в барах, например {"pressure_bar":2.4}."#;
        let label = client.label(instruction, "Давление 2,4 бара.").await.unwrap();

        assert_eq!(label.get("pressure_bar").and_then(serde_json::Value::as_f64), Some(2.4));
        println!("{}", serde_json::Value::Object(label));
    }

    #[tokio::test]
    async fn labels_with_anthropic_messages() {
        let server = MockServer::start().await;
        let instruction = "Return JSON with an integer answer.";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("authorization", "Bearer test-key"))
            .and(header("anthropic-version", "2026-10-21"))
            .and(body_json(json!({
                "model": "claude-opus-5-5",
                "max_tokens": 4096,
                "system": instruction,
                "messages": [{"role": "user", "content": "2+2"}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "ignored"},
                    {"type": "text", "text": "```json\n{\"answer\":"},
                    {"type": "text", "text": "4}\n```"}
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let config = serde_json::from_value(json!({
            "api": "anthropic_messages",
            "baseUrl": format!("{}/v1/messages", server.uri()),
            "model": "claude-opus-5-5"
        }))
        .unwrap();
        let client = TeacherClient::new("test-key", config).unwrap();
        assert_eq!(client.label(instruction, "2+2").await.unwrap()["answer"], json!(4));
    }

    #[tokio::test]
    async fn labels_with_responses() {
        let server = MockServer::start().await;
        let instruction = "Return JSON with an integer answer.";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_json(json!({
                "model": "gpt-5.3-codex",
                "max_output_tokens": 4096,
                "instructions": instruction,
                "input": "2+2",
                "text": {"format": {"type": "json_object"}},
                "store": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "completed",
                "output": [
                    {"type": "reasoning"},
                    {"type": "message", "phase": "commentary", "content": [
                        {"type": "output_text", "text": "I will calculate that."}
                    ]},
                    {"type": "message", "phase": "final_answer", "content": [
                        {"type": "output_text", "text": "{\"answer\":4}"}
                    ]}
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let config = serde_json::from_value(json!({
            "api": "responses",
            "baseUrl": format!("{}/v1", server.uri()),
            "model": "gpt-5.3-codex"
        }))
        .unwrap();
        let client = TeacherClient::new("test-key", config).unwrap();
        assert_eq!(client.label(instruction, "2+2").await.unwrap()["answer"], json!(4));
    }

    #[tokio::test]
    #[ignore = "sends a paid request to AIMaker"]
    async fn aimaker_opus_live_label() {
        let api_key = std::env::var("AIMAKER_API_KEY").expect("set AIMAKER_API_KEY");
        let model = std::env::var("AIMAKER_OPUS_MODEL").expect("set AIMAKER_OPUS_MODEL");
        let config = TeacherConfig {
            api: TeacherApi::AnthropicMessages,
            base_url: "https://api.aimaker.cloud/v1".to_owned(),
            model,
            max_output_tokens: 512,
            disable_chat_thinking: false,
        };
        let client = TeacherClient::new(&api_key, config).unwrap();
        let instruction = r#"Сложи числа и верни только JSON с целым полем answer, например {"answer":3}."#;
        let label = Value::Object(client.label(instruction, "2+2").await.expect("AIMaker Opus label request"));

        assert_eq!(label, json!({"answer": 4}));
        println!("{}", label);
    }

    #[test]
    fn rejects_incomplete_and_refused_labels() {
        let incomplete = TeacherApi::Responses.answer_text(&json!({
            "status": "incomplete",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "{\"answer\":4}"}]}]
        }));
        assert!(matches!(incomplete, Err(super::TeacherError::Incomplete(_))));

        let refused = TeacherApi::Responses.answer_text(&json!({
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "declined"}]}]
        }));
        assert!(matches!(refused, Err(super::TeacherError::Refused)));
    }

    const ADDITION_INSTRUCTION: &str =
        r#"Сложи числа и верни JSON с одним целым полем answer. Пример JSON: {"answer":3}."#;
    const ADDITION_EXAMPLES: [(&str, i64); 2] = [("2+2", 4), ("7+8", 15)];

    async fn build_addition_dataset(client: &TeacherClient) -> Vec<u8> {
        use crate::training::batch::build_dataset;

        let inputs = ADDITION_EXAMPLES.map(|(input, _)| input);
        let jsonl = build_dataset(client, ADDITION_INSTRUCTION, &inputs, |_| {}).await.unwrap();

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

        let client = TeacherClient::new("test-key", chat_config(&server.uri(), "deepseek-flash")).unwrap();
        build_addition_dataset(&client).await;
    }

    #[tokio::test]
    #[ignore = "sends two paid requests to AIMaker"]
    async fn aimaker_live_dataset() {
        use crate::storage::write_atomic;

        let client = aimaker_client();

        let jsonl = build_addition_dataset(&client).await;
        let path = std::env::temp_dir().join(format!("mirai-training-{}", uuid::Uuid::new_v4())).join("train.jsonl");

        write_atomic(&path, &jsonl).unwrap();
        println!("{}", path.display());
    }
}
