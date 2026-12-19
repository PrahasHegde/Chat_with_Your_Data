import { useInfo } from "@/api/queries";
import { useStored } from "@/components/useStored";

/** Friendly names for the models the app comes with. Others are shown by their id. */
const KNOWN: Record<string, { name: string; hint: string }> = {
  "openai/gpt-oss-120b": {
    name: "GPT-OSS 120B",
    hint: "The most accurate. Best for most questions",
  },
  "openai/gpt-oss-120b:low": {
    name: "GPT-OSS 120B Quick",
    hint: "Thinks less. Faster, but less careful",
  },
  "openai/gpt-oss-20b": { name: "GPT-OSS 20B", hint: "Smaller. For simple lookups" },
  "qwen/qwen3.8-27b": { name: "Qwen 3.8 27B", hint: "A different model, for a second opinion" },
};

export const describeModel = (id: string) =>
  KNOWN[id] ?? { name: id.split("/").at(-1) ?? id, hint: "" };

/** The model chosen in this browser, or the server's default. */
export function useModel() {
  const { data: info } = useInfo();
  const [stored, setModel] = useStored("model");
  const models = info?.models ?? [];
  return { models, model: models.find((m) => m === stored) ?? models[0], setModel };
}
