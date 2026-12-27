export const models = ["Llama-3-8B-Instruct", "Qwen3-8B"]
export const methods = ["DENPO learner", "DENPO explorer", "ONPO", "Iterative DPO", "SPPO", "INPO", "Base"]
export const metrics = ["ae2_mini_lc", "mt_bench", "arena_hard"] as const
export type Metric = (typeof metrics)[number]
export const names = { ae2_mini_lc: "AlpacaEval 2 LC", mt_bench: "MT-Bench", arena_hard: "Arena-Hard" }
export const colors: Record<string, string> = {
  "DENPO learner": "#6946ec",
  "DENPO explorer": "#cc4daa",
  INPO: "#db6686",
  SPPO: "#2e92db",
  "Iterative DPO": "#f29a27",
  ONPO: "#10a78a",
  Base: "#939ba9",
}
export const steps = ["9.375e-4", "1.875e-3", "3.75e-3", "7.5e-3"]
export const tau = ["6.25e-4", "1.25e-3", "2.5e-3", "2.5e-3"]
export const fixed = (method: string) => ["Base", "Iterative DPO", "SPPO"].includes(method)
export function inverse(method: string, step = steps[0]) {
  return method === "SPPO" ? "1e-3" : fixed(method) ? "" : step
}
export const repository = "https://github.com/ntlfi/ENPO"
export const commit = "bfaf407ba5165acb334ddc2dc431db1706dd4ff7"
export const source = repository + "/blob/" + commit
export const benchmark = {
  ae2_mini_lc: {
    short: "AE2 LC",
    unit: "Win rate",
    description: "AlpacaEval 2 · 805 prompts. Report the length-controlled win rate as a percentage.",
  },
  mt_bench: {
    short: "MT-Bench",
    unit: "Score / 10",
    description: "80 two-turn questions. Average the single-answer grades on a 0–10 scale.",
  },
  arena_hard: {
    short: "Arena-Hard",
    unit: "Win rate",
    description:
      "Arena-Hard v0.1 · 500 prompts against GPT-4-0314. Report the Bradley–Terry win rate without length or style controls. Record the comparison pool, which can affect the fit.",
  },
}
export const reference = {
  os: "Linux",
  python: "3.11",
  torch: "2.11.0+cu126",
  genTorch: "2.11.0+cu130",
  trainCuda: "12.6",
  generationCuda: "13.0",
  vllm: "0.26.0",
  transformers: "5.6.2",
  genTransformers: "5.14.1",
  deepspeed: "0.18.9",
  accelerate: "1.13.0",
}

export const initial = {
  model: models[0],
  method: "INPO",
  step: steps[0],
  iteration: "3",
  seed: "2",
  count: "8",
  ae2_mini_lc: "",
  mt_bench: "",
  arena_hard: "",
}
export type Form = typeof initial
