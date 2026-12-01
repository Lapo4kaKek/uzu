use super::{dataset::write_example, teacher::TeacherClient};
use crate::error::{AppError, AppResult};

pub(super) async fn build_dataset(
    client: &TeacherClient,
    instruction: &str,
    inputs: &[impl AsRef<str>],
    on_labeled: impl Fn(usize),
) -> AppResult<Vec<u8>> {
    if instruction.trim().is_empty() || inputs.is_empty() {
        return Err(AppError::msg("A training instruction and at least one input are required"));
    }

    if let Some(index) = inputs.iter().position(|input| input.as_ref().trim().is_empty()) {
        return Err(AppError::msg(format!("Input {} is empty", index + 1)));
    }

    let mut output = Vec::new();
    for (index, input) in inputs.iter().enumerate() {
        let input = input.as_ref();
        let row = index + 1;
        let label = client
            .label(instruction, input)
            .await
            .map_err(|error| AppError::msg(format!("Input {row}: labeling failed: {error}")))?;
        write_example(&mut output, instruction, input, &label)
            .map_err(|error| AppError::msg(format!("Input {row}: writing training example failed: {error}")))?;
        on_labeled(row);
    }

    Ok(output)
}
