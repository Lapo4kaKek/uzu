import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { TrainingService } from "@/platform/services/training";
import { useTrainingStore } from "@/stores/use-training-store";
import { TrainingDialog } from "./training-dialog";

const initialState = useTrainingStore.getState();

beforeEach(() => {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
});

afterEach(() => {
  cleanup();
  useTrainingStore.setState(initialState, true);
  vi.unstubAllGlobals();
});

it("trains with the chosen dataset and shows the saved adapter path", async () => {
  const chooseDirectory = vi.fn<TrainingService["chooseDirectory"]>();
  chooseDirectory.mockResolvedValueOnce("/tmp/training-data").mockResolvedValueOnce("/tmp/mlx-env");
  const train = vi.fn<TrainingService["train"]>(async (_request, onOutput) => {
    onOutput("Iteration 5");
    return "/tmp/training-result/adapters";
  });

  render(<TrainingDialog open onClose={() => {}} service={{ chooseDirectory, train }} />);
  expect(screen.getByRole("button", { name: "Train" }).hasAttribute("disabled")).toBe(true);

  fireEvent.click(screen.getByRole("button", { name: "Choose dataset folder" }));
  await screen.findByText("/tmp/training-data");
  fireEvent.click(screen.getByRole("button", { name: "Choose python environment" }));
  await screen.findByText("/tmp/mlx-env");
  fireEvent.change(screen.getByLabelText("Student model"), { target: { value: "mlx-community/test-model" } });
  fireEvent.click(screen.getByRole("button", { name: "Train" }));

  await waitFor(() => {
    expect(train).toHaveBeenCalledWith(
      {
        datasetDirectory: "/tmp/training-data",
        pythonEnvironment: "/tmp/mlx-env",
        model: "mlx-community/test-model",
        iterations: 5,
      },
      expect.any(Function),
    );
  });
  expect(await screen.findByText("/tmp/training-result/adapters")).toBeTruthy();
  expect(screen.getByText("Iteration 5")).toBeTruthy();
});

it("sends a teacher URL, key, model and inputs along with the student settings", async () => {
  const chooseDirectory = vi.fn<TrainingService["chooseDirectory"]>(async () => "/tmp/mlx-env");
  const train = vi.fn<TrainingService["train"]>(async () => "/tmp/training-result/adapters");
  render(<TrainingDialog open onClose={() => {}} service={{ chooseDirectory, train }} />);

  fireEvent.click(screen.getByRole("radio", { name: "Generate with teacher" }));
  expect(screen.queryByRole("button", { name: "Choose dataset folder" })).toBeNull();
  fireEvent.change(screen.getByLabelText("API format"), { target: { value: "anthropic_messages" } });
  fireEvent.change(screen.getByLabelText("Teacher URL"), { target: { value: "https://example.test/v1/messages" } });
  fireEvent.change(screen.getByLabelText("Teacher model"), { target: { value: "opus" } });

  const key = screen.getByLabelText("API key");
  expect(key.getAttribute("type")).toBe("password");
  fireEvent.change(key, { target: { value: "test-key" } });
  fireEvent.change(screen.getByLabelText("Teacher instruction"), {
    target: { value: "Return JSON with an integer answer." },
  });
  fireEvent.change(screen.getByLabelText("Training inputs"), { target: { value: "2+2\n\n7+8" } });

  fireEvent.click(screen.getByRole("button", { name: "Choose python environment" }));
  await screen.findByText("/tmp/mlx-env");
  fireEvent.change(screen.getByLabelText("Student model"), { target: { value: "mlx-community/test-student" } });
  fireEvent.click(screen.getByRole("button", { name: "Train" }));

  await waitFor(() => {
    expect(train).toHaveBeenCalledWith(
      {
        pythonEnvironment: "/tmp/mlx-env",
        model: "mlx-community/test-student",
        iterations: 5,
        teacher: {
          apiKey: "test-key",
          config: {
            api: "anthropic_messages",
            baseUrl: "https://example.test/v1/messages",
            model: "opus",
            maxOutputTokens: 4096,
            disableChatThinking: false,
          },
          instruction: "Return JSON with an integer answer.",
          inputs: ["2+2", "7+8"],
        },
      },
      expect.any(Function),
    );
  });
  expect(await screen.findByText("/tmp/training-result/adapters")).toBeTruthy();
});
