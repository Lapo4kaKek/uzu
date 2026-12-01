export type TeacherApi = "chat_completions" | "anthropic_messages" | "responses";

type TeacherDataset = {
  apiKey: string;
  config: {
    api: TeacherApi;
    baseUrl: string;
    model: string;
    maxOutputTokens: number;
    disableChatThinking: boolean;
  };
  instruction: string;
  inputs: string[];
};

export type TrainingRequest = {
  pythonEnvironment: string;
  model: string;
  iterations: number;
} & ({ datasetDirectory: string; teacher?: never } | { teacher: TeacherDataset; datasetDirectory?: never });

export type TrainingService = {
  chooseDirectory(title: string): Promise<string | null>;
  train(request: TrainingRequest, onOutput: (line: string) => void): Promise<string>;
};
