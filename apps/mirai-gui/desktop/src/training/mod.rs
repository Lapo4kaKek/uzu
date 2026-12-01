mod batch;
mod dataset;
mod teacher;
mod worker;

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    error::{AppError, AppResult},
    storage::write_atomic,
};

#[tauri::command]
pub async fn preview_training_label(
    api_key: String,
    config: teacher::TeacherConfig,
    instruction: String,
    input: String,
) -> AppResult<Map<String, Value>> {
    let client = teacher::TeacherClient::new(&api_key, config).map_err(AppError::msg)?;
    client.label(&instruction, &input).await.map_err(AppError::msg)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingRequest {
    #[serde(flatten)]
    student: worker::StudentConfig,
    dataset_directory: Option<PathBuf>,
    teacher: Option<TeacherDataset>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TeacherDataset {
    api_key: String,
    config: teacher::TeacherConfig,
    instruction: String,
    inputs: Vec<String>,
}

#[derive(Default)]
pub struct TrainingState(tokio::sync::Mutex<()>);

#[tauri::command]
pub async fn train_adapter(
    state: tauri::State<'_, TrainingState>,
    request: TrainingRequest,
    on_output: tauri::ipc::Channel<String>,
) -> AppResult<PathBuf> {
    let _active = state.0.try_lock().map_err(|_| AppError::msg("Training is already running."))?;
    let jobs_directory = crate::storage::mirai_data_dir()?.join("training");
    run_training(request, &jobs_directory, move |line| {
        let _ = on_output.send(line);
    })
    .await
}

async fn run_training(
    request: TrainingRequest,
    jobs_directory: &Path,
    on_output: impl Fn(String),
) -> AppResult<PathBuf> {
    request.student.validate().await?;
    let job_directory = jobs_directory.join(uuid::Uuid::new_v4().to_string());
    let dataset_directory = match (request.dataset_directory, request.teacher) {
        (Some(directory), None) => directory,
        (None, Some(source)) => {
            let client = teacher::TeacherClient::new(&source.api_key, source.config).map_err(AppError::msg)?;
            let dataset_directory = job_directory.join("dataset");
            std::fs::create_dir_all(&dataset_directory)?;
            let total = source.inputs.len();
            on_output(format!("Labeling {total} examples with the teacher…"));
            let jsonl = batch::build_dataset(&client, &source.instruction, &source.inputs, |done| {
                on_output(format!("Teacher: {done}/{total} examples labeled"))
            })
            .await?;

            let dataset_path = dataset_directory.join("train.jsonl");
            write_atomic(&dataset_path, &jsonl)?;
            on_output(format!("Dataset saved to {}", dataset_path.display()));
            dataset_directory
        },
        _ => return Err(AppError::msg("Choose a dataset folder or generate a dataset with a teacher.")),
    };

    on_output("Starting local training…".to_owned());
    worker::train(request.student, &dataset_directory, &job_directory, on_output).await
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, os::unix::fs::PermissionsExt};

    use serde_json::{Value, json};
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_partial_json, method, path},
    };

    use super::{TrainingRequest, run_training};

    #[tokio::test]
    async fn labels_inputs_and_trains_on_the_generated_dataset() {
        let server = MockServer::start().await;
        for (input, answer) in [("2+2", 4), ("7+8", 15)] {
            Mock::given(method("POST"))
                .and(path("/v1/messages"))
                .and(body_partial_json(json!({"messages": [{"role": "user", "content": input}]})))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": json!({"answer": answer}).to_string()}]
                })))
                .expect(1)
                .mount(&server)
                .await;
        }

        let root = std::env::temp_dir().join(format!("mirai-training-test-{}", uuid::Uuid::new_v4()));
        let python_environment = root.join("python environment");
        std::fs::create_dir_all(python_environment.join("bin")).unwrap();
        std::fs::write(python_environment.join("pyvenv.cfg"), "test").unwrap();
        let python = python_environment.join("bin/python");
        std::fs::write(
            &python,
            r#"#!/bin/sh
set -eu
if [ "$2" = "-c" ]; then exit 0; fi
while [ "$#" -gt 0 ]; do
    case "$1" in
        --data) data="$2"; shift ;;
        --adapter-path) adapters="$2"; shift ;;
    esac
    shift
done
test -s "$data/train.jsonl"
mkdir -p "$adapters"
printf weights > "$adapters/adapters.safetensors"
printf '{}' > "$adapters/adapter_config.json"
printf 'Training step complete\n'
"#,
        )
        .unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o700)).unwrap();

        let request: TrainingRequest = serde_json::from_value(json!({
            "pythonEnvironment": python_environment,
            "model": "student/test",
            "iterations": 2,
            "teacher": {
                "apiKey": "test-key",
                "config": {
                    "api": "anthropic_messages",
                    "baseUrl": format!("{}/v1/messages", server.uri()),
                    "model": "teacher/test"
                },
                "instruction": "Return JSON with an integer answer.",
                "inputs": ["2+2", "7+8"]
            }
        }))
        .unwrap();

        let output = RefCell::new(Vec::new());
        let adapter = run_training(request, &root.join("jobs"), |line| output.borrow_mut().push(line)).await.unwrap();
        let dataset = adapter.parent().unwrap().join("dataset/train.jsonl");
        let labels: Vec<Value> = std::fs::read_to_string(dataset)
            .unwrap()
            .lines()
            .map(|line| {
                let example: Value = serde_json::from_str(line).unwrap();
                serde_json::from_str(example["messages"][2]["content"].as_str().unwrap()).unwrap()
            })
            .collect();
        assert_eq!(labels, [json!({"answer": 4}), json!({"answer": 15})]);
        assert!(adapter.join("adapters.safetensors").is_file());
        assert!(output.into_inner().iter().any(|line| line == "Teacher: 2/2 examples labeled"));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
