#[cfg(test)]
mod batch;
#[cfg(test)]
mod dataset;
mod teacher;
mod worker;

use serde_json::{Map, Value};

use crate::error::{AppError, AppResult};

#[tauri::command]
pub async fn preview_training_label(
    api_key: String,
    instruction: String,
    input: String,
) -> AppResult<Map<String, Value>> {
    let client = teacher::DeepSeekClient::new(&api_key).map_err(AppError::msg)?;
    client.label(&instruction, &input).await.map_err(AppError::msg)
}

#[derive(Default)]
pub struct TrainingState(tokio::sync::Mutex<()>);

#[tauri::command]
pub async fn train_adapter(
    state: tauri::State<'_, TrainingState>,
    request: worker::TrainingRequest,
    on_output: tauri::ipc::Channel<String>,
) -> AppResult<std::path::PathBuf> {
    let _active = state.0.try_lock().map_err(|_| AppError::msg("Training is already running."))?;
    let jobs_directory = crate::storage::mirai_data_dir()?.join("training");
    worker::train(request, &jobs_directory, move |line| {
        let _ = on_output.send(line);
    })
    .await
}
