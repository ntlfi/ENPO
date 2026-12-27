import { useState } from "react"
import { Download, Terminal, MonitorCog, BookOpen, ChartNoAxesColumn, ChevronDown } from "lucide-react"
import {
  type Form,
  models,
  steps,
  fixed,
  inverse,
  metrics,
  names,
  benchmark,
  reference,
  commit,
  source,
} from "../lib/schema"
import { baseModels, recipes, setup, capture, recipeFor, evaluators } from "../lib/recipes"
import { CopyCode, Select, Stats } from "./common"

export function Evaluation() {
  return (
    <div className="bench-list">
      {metrics.map((m) => (
        <section key={m}>
          <h3>{names[m]}</h3>
          <p>{benchmark[m].description}</p>
          <a className="text" href={evaluators[m]} target="_blank" rel="noreferrer">
            Evaluation toolkit
          </a>
        </section>
      ))}
    </div>
  )
}

export function Reproduce({ start, compare }: { start: Form; compare: (f: Form) => void }) {
  const [f, edit] = useState({
    ...start,
    count: ["1", "2", "4", "8"].includes(start.count) ? start.count : "8",
  })
  const [mode, setMode] = useState("full")
  const cpu = mode === "cpu",
    base = f.method === "Base"
  const recipe = recipeFor(f, mode)
  function choose(key: keyof Form, label: string, items: string[]) {
    return (
      <label className="field">
        <span>{label}</span>
        <Select
          value={f[key]}
          onChange={(e) => {
            const v = e.target.value
            edit({
              ...f,
              [key]: v,
              ...(key === "method"
                ? {
                    iteration: v === "Base" ? "0" : f.iteration === "0" ? "3" : f.iteration,
                    step: steps.includes(f.step) ? f.step : steps[0],
                  }
                : {}),
            })
            if (key === "method" && v === "Base") setMode("full")
          }}
        >
          {items.map((v) => (
            <option key={v} value={v}>
              {v}
            </option>
          ))}
        </Select>
      </label>
    )
  }
  function download() {
    if (!recipe) return
    const a = document.createElement("a")
    a.href = URL.createObjectURL(new Blob([recipe.script], { type: "text/plain" }))
    a.download = "nashbench-" + recipe.id + "-" + mode + ".sh"
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }
  const qwen = f.model === models[1]
  return (
    <div className="two-col">
      <aside className="panel pad config">
        <h2>
          <MonitorCog /> Configuration
        </h2>
        <div className="fields">
          {choose("method", "Method", [...Object.keys(recipes), "Base"])}
          {!cpu && choose("model", "Base model", models)}
          {!base && (
            <>
              <label className="field">
                <span>Training mode</span>
                <Select value={mode} onChange={(e) => setMode(e.target.value)}>
                  <option value="full">Standard · 20,000 prompts</option>
                  <option value="pilot">Pilot · 512 prompts</option>
                  <option value="cpu">CPU demo · 8 prompts</option>
                </Select>
              </label>
              {!cpu && !fixed(f.method) && choose("step", "Inverse step size · 1/η", steps)}
              {!cpu && f.method === "SPPO" && <div className="hint">Fixed 1/η = {inverse(f.method)}</div>}
              {!cpu && (
                <div className="fields">
                  {choose("iteration", "Iterations", ["1", "2", "3"])}
                  {choose("count", "GPU count", ["1", "2", "4", "8"])}
                </div>
              )}
              <label className="field">
                <span>Seed</span>
                <input
                  type="text"
                  inputMode="numeric"
                  maxLength={10}
                  value={f.seed}
                  onChange={(e) => edit({ ...f, seed: e.target.value })}
                />
              </label>
              {!recipe && <span className="error">Choose a seed from 0 to 4294967295.</span>}
            </>
          )}
        </div>
        {recipe && (
          <>
            <button className="btn primary full" onClick={download}>
              <Download size={17} />
              Download training script
            </button>
            <p className="hint">Bash script for a fresh directory. Review the commands before starting.</p>
          </>
        )}
      </aside>
      <div className="guide">
        <section className="panel pad">
          <h2>
            <Terminal /> {base ? "Base checkpoint" : f.method + " training"}
          </h2>
          {base ? (
            <>
              <p>Evaluate the original checkpoint without updating its weights.</p>
              <CopyCode text={baseModels[models.indexOf(f.model)]} />
            </>
          ) : recipe ? (
            <>
              <p>
                {recipes[f.method].description}{" "}
                {cpu
                  ? "The offline demo uses tiny random models and synthetic prompts."
                  : mode === "pilot"
                    ? "A pilot checks memory and checkpoint loading. Keep pilot scores separate."
                    : "Each iteration uses 20,000 fresh UltraFeedback prompts and a global batch of 128."}
              </p>
              <details className="setup">
                <summary>
                  Set up a fresh machine <ChevronDown size={17} />
                </summary>
                <p>
                  {cpu
                    ? "Install Git and Python 3.11."
                    : "Use Linux, Git, Conda and a driver compatible with the selected CUDA builds. Install the two environments separately."}
                </p>
                <CopyCode text={setup + "\n" + recipe.dependencies} />
                {!cpu && !qwen && (
                  <>
                    <p>
                      Obtain access to Meta-Llama-3-8B-Instruct and sign in to Hugging Face on your machine.
                    </p>
                    <CopyCode text="hf auth login" />
                  </>
                )}
              </details>
              <h3>Training command</h3>
              <p className="hint">
                {cpu
                  ? "Activate the demo environment."
                  : "From the training directory, activate llm_train. With " +
                    f.count +
                    " GPUs, gradient accumulation is " +
                    64 / +f.count +
                    " steps."}
              </p>
              <CopyCode text={recipe.command} />
              <h3>Checkpoint</h3>
              <CopyCode text={recipe.checkpoint} />
              <p className="hint">
                {recipe.id === "denpo"
                  ? "One training process produces both learner and explorer checkpoints. "
                  : ""}
                For an interrupted experiment, append <code>--resume</code> to the same command. Use a fresh
                output directory for a new experiment.
              </p>
              <a
                href={source + "/algos/specs/" + (recipe.id === "denpo" ? "enpo" : recipe.id) + ".md"}
                className="text"
                target="_blank"
                rel="noreferrer"
              >
                <BookOpen size={16} /> Algorithm and hyperparameters
              </a>
            </>
          ) : (
            <p>Check the configuration to generate a command.</p>
          )}
        </section>
        {!cpu && !base && (
          <section className="panel pad">
            <h2>
              <MonitorCog /> Environment
            </h2>
            <Stats
              items={[
                ["Python", reference.python],
                ["Training", "PyTorch " + reference.torch + " · CUDA 12.6"],
                ["Generation", "vLLM " + reference.vllm + " · CUDA 13.0"],
                ["Model", baseModels[models.indexOf(f.model)]],
                [
                  "Token limits",
                  qwen ? "1,024 new · 2,048 training · thinking off" : "512 new · 1,024 training",
                ],
                ["Training code", commit.slice(0, 10)],
              ]}
            />
            <p>
              Reference training used 8 × H100. For unseeded checkpoints, the builder defaults to seed 2.
              Software changes can affect the scores. On other machines, including 8 × RTX A6000, check memory
              and driver compatibility with a pilot. Record both CUDA builds if they differ from the defaults.
            </p>
            <details className="setup">
              <summary>
                Capture environment details <ChevronDown size={17} />
              </summary>
              <CopyCode text={capture} />
            </details>
          </section>
        )}
        {!cpu && (
          <section className="panel pad">
            <h2>
              <ChartNoAxesColumn /> Evaluate the checkpoint
            </h2>
            <p>
              Training saves weights. Score them separately with the benchmark tools below. Select GPT-4o mini
              as judge and check each protocol before comparing. Tool defaults can differ and judging may
              incur API charges.
            </p>
            <Evaluation />
            <div className="actions">
              {mode === "full" && (
                <button className="btn primary" onClick={() => compare(f)}>
                  Compare my scores
                </button>
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  )
}
