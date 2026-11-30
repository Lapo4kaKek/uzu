use std::io::Write;

use serde_json::{Map, Value, json};

use crate::error::{AppError, AppResult};

pub(super) fn write_example(
    writer: &mut impl Write,
    instruction: &str,
    input: &str,
    label: &Map<String, Value>,
) -> AppResult<()> {
    if instruction.trim().is_empty() || input.trim().is_empty() {
        return Err(AppError::msg("A training instruction and input are required"));
    }

    let assistant_content = serde_json::to_string(label)?;
    let example = json!({
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": input},
            {"role": "assistant", "content": assistant_content}
        ]
    });

    let mut line = serde_json::to_vec(&example)?;
    line.push(b'\n');
    writer.write_all(&line)?;

    Ok(())
}

#[cfg(test)]
fn validate_service_report(label: &Map<String, Value>) -> AppResult<()> {
    for field in ["work_done", "open_issue"] {
        if !matches!(label.get(field), Some(Value::String(_) | Value::Null)) {
            return Err(AppError::msg(format!("Expected {field} to be a string or null")));
        }
    }

    if !matches!(label.get("pressure_bar"), Some(Value::Number(_) | Value::Null)) {
        return Err(AppError::msg("Expected pressure_bar to be a number or null"));
    }

    if label.len() != 3 {
        return Err(AppError::msg("The report contains unexpected fields"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{validate_service_report, write_example};

    #[test]
    fn writes_one_chat_example() {
        let instruction = "Преобразуй заметку в JSON-отчёт.";
        let note = "Поменял фильтр.\nДавление 2,4 бара.";
        let report = json!({
            "work_done": "Поменял фильтр",
            "pressure_bar": 2.4,
            "open_issue": null
        });
        let mut output = Vec::new();

        let label = report.as_object().unwrap();
        validate_service_report(label).unwrap();
        write_example(&mut output, instruction, note, label).unwrap();

        let line = std::str::from_utf8(&output).unwrap();
        assert!(line.ends_with('\n'));
        assert_eq!(line.lines().count(), 1);

        let example: Value = serde_json::from_str(line).unwrap();
        let messages = &example["messages"];
        assert_eq!(messages[0], json!({"role": "system", "content": instruction}));
        assert_eq!(messages[1], json!({"role": "user", "content": note}));
        assert_eq!(messages[2]["role"], "assistant");

        let content = messages[2]["content"].as_str().unwrap();
        let decoded_report: Value = serde_json::from_str(content).unwrap();
        assert_eq!(decoded_report, report);
    }

    #[test]
    fn rejects_pressure_as_text() {
        let report = json!({
            "work_done": "Поменял фильтр",
            "pressure_bar": "2.4",
            "open_issue": null
        });
        let error = validate_service_report(report.as_object().unwrap()).unwrap_err();
        assert_eq!(error.to_string(), "Expected pressure_bar to be a number or null");
    }
}
