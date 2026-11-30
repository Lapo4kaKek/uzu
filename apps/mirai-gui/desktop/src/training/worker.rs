use std::{
    path::{Path, PathBuf},
    process::Stdio,
};

use serde::Deserialize;
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, BufReader},
    process::Command,
};

use crate::error::{AppError, AppResult};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingRequest {
    python_environment: PathBuf,
    dataset_directory: PathBuf,
    model: String,
    iterations: u32,
}

pub(super) async fn train(
    request: TrainingRequest,
    jobs_directory: &Path,
    on_output: impl Fn(String),
) -> AppResult<PathBuf> {
    let python = request.python_environment.join("bin/python");
    if !request.python_environment.is_absolute()
        || !request.python_environment.join("pyvenv.cfg").is_file()
        || !python.is_file()
    {
        return Err(AppError::msg("Choose a Python virtual environment with mlx-lm[train] installed."));
    }

    let train_file = request.dataset_directory.join("train.jsonl");
    if !request.dataset_directory.is_absolute()
        || !train_file.metadata().is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
    {
        return Err(AppError::msg("Choose a folder containing a non-empty train.jsonl."));
    }

    let model = request.model.trim();
    if model.is_empty() || model.starts_with('-') {
        return Err(AppError::msg("Enter a Hugging Face model ID or an absolute model folder path."));
    }
    if request.iterations == 0 {
        return Err(AppError::msg("Set at least one training step."));
    }

    let job_directory = jobs_directory.join(uuid::Uuid::new_v4().to_string());
    let adapter_directory = job_directory.join("adapters");
    std::fs::create_dir_all(&job_directory)?;

    let mut child = Command::new(python)
        .args(["-I", "-u", "-m", "mlx_lm", "lora", "--model", model, "--train", "--data"])
        .arg(&request.dataset_directory)
        .args(["--fine-tune-type", "lora", "--mask-prompt", "--batch-size", "1", "--iters"])
        .arg(request.iterations.to_string())
        .arg("--steps-per-report")
        .arg((request.iterations / 10).clamp(1, 10).to_string())
        .arg("--adapter-path")
        .arg(&adapter_directory)
        .current_dir(&job_directory)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|error| AppError::msg(format!("Could not start MLX LM: {error}")))?;

    let stdout = child.stdout.take().ok_or_else(|| AppError::msg("MLX LM stdout is unavailable"))?;
    let stderr = child.stderr.take().ok_or_else(|| AppError::msg("MLX LM stderr is unavailable"))?;
    let (status, (), ()) =
        futures::try_join!(child.wait(), relay_lines(stdout, &on_output), relay_lines(stderr, &on_output))?;

    if !status.success() {
        return Err(AppError::msg(format!("MLX LM exited with {status}. See the training output.")));
    }

    for name in ["adapters.safetensors", "adapter_config.json"] {
        if !adapter_directory.join(name).metadata().is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0) {
            return Err(AppError::msg(format!("MLX LM finished without writing {name}.")));
        }
    }

    Ok(adapter_directory)
}

async fn relay_lines(
    stream: impl AsyncRead + Unpin,
    on_output: &impl Fn(String),
) -> std::io::Result<()> {
    let mut lines = BufReader::new(stream).lines();
    while let Some(line) = lines.next_line().await? {
        if !line.trim().is_empty() {
            on_output(line);
        }
    }
    Ok(())
}
