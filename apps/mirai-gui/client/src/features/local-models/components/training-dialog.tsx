import { useEffect, useId, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Modal } from "@/components/ui/modal";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { TextField } from "@/components/ui/text-field";
import type { TrainingService } from "@/platform/services/training";
import { useTrainingStore } from "@/stores/use-training-store";
import { emptyTeacherForm, TeacherFields } from "./teacher-fields";

type Props = {
  open: boolean;
  onClose: () => void;
  service: TrainingService;
};

export function TrainingDialog({ open, onClose, service }: Props) {
  const [source, setSource] = useState<"folder" | "teacher">("folder");
  const [teacher, setTeacher] = useState(emptyTeacherForm);
  const [datasetDirectory, setDatasetDirectory] = useState("");
  const [pythonEnvironment, setPythonEnvironment] = useState("");
  const [model, setModel] = useState("");
  const [iterations, setIterations] = useState("5");
  const [choosing, setChoosing] = useState(false);
  const [selectionError, setSelectionError] = useState<string | null>(null);
  const fieldId = useId();
  const outputRef = useRef<HTMLPreElement>(null);

  const running = useTrainingStore((state) => state.running);
  const output = useTrainingStore((state) => state.output);
  const adapterDirectory = useTrainingStore((state) => state.adapterDirectory);
  const error = useTrainingStore((state) => state.error);
  const train = useTrainingStore((state) => state.train);

  useEffect(() => {
    const view = outputRef.current;
    if (open && view) view.scrollTop = view.scrollHeight;
  }, [open, output]);

  const chooseDirectory = async (title: string, select: (directory: string) => void) => {
    setSelectionError(null);
    setChoosing(true);
    try {
      const directory = await service.chooseDirectory(title);
      if (directory) select(directory);
    } catch (error) {
      setSelectionError(error instanceof Error ? error.message : String(error));
    } finally {
      setChoosing(false);
    }
  };

  const steps = Number(iterations);
  const maxOutputTokens = Number(teacher.maxOutputTokens);
  const inputs = teacher.examples.split(/\r?\n/).filter((line) => line.trim());
  const isPositiveInteger = (value: number) => Number.isInteger(value) && value > 0 && value <= 0xffffffff;
  const sourceReady =
    source === "folder"
      ? Boolean(datasetDirectory)
      : Boolean(
          teacher.baseUrl.trim() && teacher.model.trim() && teacher.apiKey.trim() && teacher.instruction.trim(),
        ) &&
        inputs.length > 0 &&
        isPositiveInteger(maxOutputTokens);
  const canTrain =
    !running && !choosing && sourceReady && Boolean(pythonEnvironment && model.trim()) && isPositiveInteger(steps);

  const handleTrain = () => {
    if (!canTrain) return;

    const student = { pythonEnvironment, model: model.trim(), iterations: steps };
    if (source === "folder") {
      void train(service, { ...student, datasetDirectory });
    } else {
      void train(service, {
        ...student,
        teacher: {
          apiKey: teacher.apiKey.trim(),
          config: {
            api: teacher.api,
            baseUrl: teacher.baseUrl.trim(),
            model: teacher.model.trim(),
            maxOutputTokens,
            disableChatThinking: teacher.api === "chat_completions" && teacher.disableChatThinking,
          },
          instruction: teacher.instruction.trim(),
          inputs,
        },
      });
    }
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Train adapter"
      primaryLabel={running ? "Training…" : "Train"}
      primaryDisabled={!canTrain}
      onPrimary={handleTrain}
      secondaryLabel="Close"
    >
      <div className="flex max-h-[calc(100dvh-10rem)] flex-col gap-3 overflow-y-auto">
        <SegmentedControl
          ariaLabel="Dataset source"
          value={source}
          options={[
            { value: "folder", label: "Existing dataset", disabled: running || choosing },
            { value: "teacher", label: "Generate with teacher", disabled: running || choosing },
          ]}
          onChange={(value) => setSource(value === "teacher" ? "teacher" : "folder")}
        />

        {source === "teacher" && <TeacherFields value={teacher} onChange={setTeacher} disabled={running} />}

        {[
          ...(source === "folder"
            ? [
                {
                  label: "Dataset folder",
                  path: datasetDirectory,
                  hint: "Folder containing train.jsonl",
                  select: setDatasetDirectory,
                },
              ]
            : []),
          {
            label: "Python environment",
            path: pythonEnvironment,
            hint: "Virtual environment with mlx-lm[train]",
            select: setPythonEnvironment,
          },
        ].map(({ label, path, hint, select }) => (
          <div key={label} className="flex items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="text-sm text-text-primary">{label}</p>
              <p className="truncate text-xs text-text-muted" title={path || undefined}>
                {path || hint}
              </p>
            </div>
            <Button
              kind="secondary"
              size="sm"
              className="shrink-0"
              ariaLabel={`Choose ${label.toLowerCase()}`}
              disabled={running || choosing}
              onClick={() => void chooseDirectory(label, select)}
            >
              Choose…
            </Button>
          </div>
        ))}

        <div>
          <label className="mb-1 block text-sm" htmlFor={`${fieldId}-model`}>
            Student model
          </label>
          <TextField
            controlProps={{
              id: `${fieldId}-model`,
              value: model,
              placeholder: "Hugging Face ID or absolute path",
              disabled: running,
              onChange: (event) => setModel(event.target.value),
            }}
          />
        </div>

        <div>
          <label className="mb-1 block text-sm" htmlFor={`${fieldId}-steps`}>
            Training steps
          </label>
          <TextField
            controlProps={{
              id: `${fieldId}-steps`,
              type: "number",
              min: 1,
              step: 1,
              value: iterations,
              disabled: running,
              onChange: (event) => setIterations(event.target.value),
            }}
          />
        </div>

        {(running || output.length > 0) && (
          <pre
            ref={outputRef}
            aria-label="Training output"
            className="max-h-32 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-bg-hover p-2 text-xs text-text-secondary"
          >
            {output.length > 0 ? output.join("\n") : "Preparing training…"}
          </pre>
        )}
        {selectionError && (
          <p role="alert" className="break-words text-sm text-red-500">
            {selectionError}
          </p>
        )}
        {error && (
          <p role="alert" className="break-words text-sm text-red-500">
            {error}
          </p>
        )}
        {adapterDirectory && (
          <div role="status" className="text-sm">
            <p>Adapter saved</p>
            <p className="break-all text-xs text-text-muted">{adapterDirectory}</p>
          </div>
        )}
      </div>
    </Modal>
  );
}
