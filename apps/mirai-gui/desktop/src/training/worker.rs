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
pub(super) struct StudentConfig {
    python_environment: PathBuf,
    model: String,
    iterations: u32,
}

impl StudentConfig {
    pub(super) async fn validate(&self) -> AppResult<()> {
        let python = self.python_environment.join("bin/python");
        if !self.python_environment.is_absolute()
            || !self.python_environment.join("pyvenv.cfg").is_file()
            || !python.is_file()
        {
            return Err(AppError::msg("Choose a Python virtual environment with mlx-lm[train] installed."));
        }

        let model = self.model.trim();
        if model.is_empty() || model.starts_with('-') {
            return Err(AppError::msg("Enter a Hugging Face model ID or an absolute model folder path."));
        }
        let model_path = Path::new(model);
        if model_path.is_absolute() && !model_path.join("config.json").is_file() {
            return Err(AppError::msg("The student model folder must contain config.json."));
        }
        if self.iterations == 0 {
            return Err(AppError::msg("Set at least one training step."));
        }

        let status = Command::new(python)
            .args(["-I", "-c", "from importlib.util import find_spec; raise SystemExit(find_spec('mlx_lm') is None)"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .status()
            .await?;
        if !status.success() {
            return Err(AppError::msg("Install mlx-lm[train] in the selected Python environment."));
        }

        Ok(())
    }
}

pub(super) async fn train(
    request: StudentConfig,
    dataset_directory: &Path,
    job_directory: &Path,
    on_output: impl Fn(String),
) -> AppResult<PathBuf> {
    let train_file = dataset_directory.join("train.jsonl");
    if !dataset_directory.is_absolute()
        || !train_file.metadata().is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
    {
        return Err(AppError::msg("Choose a folder containing a non-empty train.jsonl."));
    }

    let adapter_directory = job_directory.join("adapters");
    std::fs::create_dir_all(job_directory)?;
    let python = request.python_environment.join("bin/python");
    let model = request.model.trim();

    let mut child = Command::new(python)
        .args(["-I", "-u", "-m", "mlx_lm", "lora", "--model", model, "--train", "--data"])
        .arg(dataset_directory)
        .args(["--fine-tune-type", "lora", "--mask-prompt", "--batch-size", "1", "--iters"])
        .arg(request.iterations.to_string())
        .arg("--steps-per-report")
        .arg((request.iterations / 10).clamp(1, 10).to_string())
        .arg("--adapter-path")
        .arg(&adapter_directory)
        .current_dir(job_directory)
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
