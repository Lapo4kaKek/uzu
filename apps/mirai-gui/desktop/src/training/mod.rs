mod teacher;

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
