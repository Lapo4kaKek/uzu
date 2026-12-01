import { Channel } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import type { TrainingService } from ".";
import { invoke } from "../shared/invoke";

const terminalControlSequence = new RegExp(String.fromCharCode(27) + "\\[[0-?]*[ -/]*[@-~]", "g");

export const tauriTraining: TrainingService = {
  chooseDirectory: (title) => open({ title, directory: true, multiple: false }),
  train: (request, onOutput) => {
    const channel = new Channel<string>();
    channel.onmessage = (line) => onOutput(line.replace(terminalControlSequence, ""));
    return invoke<string>("train_adapter", { request, onOutput: channel });
  },
};
