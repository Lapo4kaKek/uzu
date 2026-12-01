import { useId } from "react";
import { Checkbox } from "@/components/ui/checkbox";
import { TextField } from "@/components/ui/text-field";
import type { TeacherApi } from "@/platform/services/training";

export type TeacherForm = {
  api: TeacherApi;
  baseUrl: string;
  model: string;
  apiKey: string;
  maxOutputTokens: string;
  disableChatThinking: boolean;
  instruction: string;
  examples: string;
};

export const emptyTeacherForm: TeacherForm = {
  api: "chat_completions",
  baseUrl: "",
  model: "",
  apiKey: "",
  maxOutputTokens: "4096",
  disableChatThinking: false,
  instruction: "",
  examples: "",
};

const API_OPTIONS: { value: TeacherApi; label: string; url: string }[] = [
  {
    value: "chat_completions",
    label: "Chat Completions",
    url: "https://api.deepseek.com/chat/completions",
  },
  {
    value: "anthropic_messages",
    label: "Anthropic Messages",
    url: "https://api.anthropic.com/v1/messages",
  },
  {
    value: "responses",
    label: "OpenAI Responses",
    url: "https://api.openai.com/v1/responses",
  },
];

type Props = {
  value: TeacherForm;
  onChange: (value: TeacherForm) => void;
  disabled: boolean;
};

export function TeacherFields({ value, onChange, disabled }: Props) {
  const id = useId();
  const urlExample = API_OPTIONS.find((option) => option.value === value.api)?.url;

  return (
    <fieldset className="flex min-w-0 flex-col gap-3" disabled={disabled}>
      <legend className="mb-2 text-sm font-medium">Teacher</legend>
      <div>
        <label className="mb-1 block text-sm" htmlFor={`${id}-api`}>
          API format
        </label>
        <select
          id={`${id}-api`}
          className="h-9 w-full rounded-lg bg-control-fill px-2 text-sm text-text-primary"
          value={value.api}
          onChange={(event) => onChange({ ...value, api: event.target.value as TeacherApi })}
        >
          {API_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </div>

      {(
        [
          { key: "baseUrl", label: "Teacher URL", placeholder: urlExample, type: "url" },
          { key: "model", label: "Teacher model", placeholder: "Model ID from the provider", type: "text" },
          { key: "apiKey", label: "API key", type: "password" },
          { key: "maxOutputTokens", label: "Output token limit", type: "number" },
        ] as const
      ).map(({ key, label, type, ...props }) => (
        <div key={key}>
          <label className="mb-1 block text-sm" htmlFor={`${id}-${key}`}>
            {label}
          </label>
          <TextField
            controlProps={{
              ...props,
              id: `${id}-${key}`,
              type,
              autoComplete: key === "apiKey" ? "off" : undefined,
              min: type === "number" ? 1 : undefined,
              value: value[key],
              onChange: (event) => onChange({ ...value, [key]: event.target.value }),
            }}
          />
        </div>
      ))}

      {value.api === "chat_completions" && (
        <label className="flex items-center gap-2 text-sm">
          <Checkbox
            checked={value.disableChatThinking}
            onChange={(checked) => onChange({ ...value, disableChatThinking: checked })}
            disabled={disabled}
          />
          Disable thinking
        </label>
      )}

      {(
        [
          {
            key: "instruction",
            label: "Teacher instruction",
            placeholder: 'Add the numbers and return a JSON object like {"answer":4}.',
          },
          {
            key: "examples",
            label: "Training inputs",
            placeholder: "2+2\n7+8",
          },
        ] as const
      ).map(({ key, label, placeholder }) => (
        <div key={key}>
          <label className="mb-1 block text-sm" htmlFor={`${id}-${key}`}>
            {label}
          </label>
          <textarea
            id={`${id}-${key}`}
            className="w-full rounded-lg bg-control-fill px-3 py-2 text-sm text-text-primary"
            placeholder={placeholder}
            rows={3}
            value={value[key]}
            onChange={(event) => onChange({ ...value, [key]: event.target.value })}
          />
          <p className="text-xs text-text-muted">
            {key === "instruction" ? "Ask for one JSON object per input." : "One example per line."}
          </p>
        </div>
      ))}
    </fieldset>
  );
}
