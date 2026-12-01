import { create } from "zustand";
import type { TrainingRequest, TrainingService } from "@/platform/services/training";

type TrainingState = {
  running: boolean;
  output: string[];
  adapterDirectory: string | null;
  error: string | null;
  train: (service: TrainingService, request: TrainingRequest) => Promise<void>;
};

export const useTrainingStore = create<TrainingState>((set, get) => ({
  running: false,
  output: [],
  adapterDirectory: null,
  error: null,
  train: async (service, request) => {
    if (get().running) return;

    set({ running: true, output: [], adapterDirectory: null, error: null });
    try {
      const adapterDirectory = await service.train(request, (line) => {
        set(({ output }) => ({ output: [...output.slice(-39), line] }));
      });
      set({ adapterDirectory });
    } catch (error) {
      set({ error: error instanceof Error ? error.message : String(error) });
    } finally {
      set({ running: false });
    }
  },
}));
