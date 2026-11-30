use serde_json::{Map, Value};

use super::{dataset::write_example, teacher::DeepSeekClient};
use crate::error::{AppError, AppResult};

pub(super) async fn build_dataset(
    client: &DeepSeekClient,
    instruction: &str,
    inputs: &[&str],
    validate_label: impl Fn(&Map<String, Value>) -> AppResult<()>,
) -> AppResult<Vec<u8>> {
    if instruction.trim().is_empty() || inputs.is_empty() {
        return Err(AppError::msg("A training instruction and at least one input are required"));
    }

    if let Some(index) = inputs.iter().position(|input| input.trim().is_empty()) {
        return Err(AppError::msg(format!("Input {} is empty", index + 1)));
    }

    let mut output = Vec::new();
    for (index, &input) in inputs.iter().enumerate() {
        let row = index + 1;
        let label = client
            .label(instruction, input)
            .await
            .map_err(|error| AppError::msg(format!("Input {row}: labeling failed: {error}")))?;

        validate_label(&label).map_err(|error| AppError::msg(format!("Input {row}: invalid label: {error}")))?;
        write_example(&mut output, instruction, input, &label)
            .map_err(|error| AppError::msg(format!("Input {row}: writing training example failed: {error}")))?;
    }

    Ok(output)
}
