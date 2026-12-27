import { useState } from "react"
import { GitCompareArrows, Terminal, LockKeyhole } from "lucide-react"
import { Select, ModelSwitch, MetricSwitch } from "./common"
import {
  fixed,
  inverse,
  methods,
  models,
  metrics,
  steps,
  names,
  benchmark,
  type Form,
  type Metric,
} from "../lib/schema"
import {
  competition,
  rankResults,
  settingId,
  formFor,
  compareRun,
  scoreLabel,
  type Ranked,
  checkpointName,
  dateLabel,
} from "../lib/results"

type CompareProps = {
  model: string
  choose: (m: string) => void
  metric: Metric
  rank: (m: Metric) => void
  pair: string[]
  round: string
  local: Form | null
  reproduce: (f: Form) => void
  protocol: () => void
}

function Difference({ delta, m }: { delta: number | null; m: Metric }) {
  return (
    <strong className={delta == null || Math.abs(delta) < 0.005 ? "muted" : delta > 0 ? "pos" : "neg"}>
      {delta == null
        ? "—"
        : (delta >= 0.005 ? "+" : "") +
          (Math.abs(delta) < 0.005 ? 0 : delta).toFixed(2) +
          (m === "mt_bench" ? "" : " pp")}
    </strong>
  )
}

function Checkpoint({
  title,
  item,
  options,
  select,
  reproduce,
}: {
  title: string
  item: Ranked
  options: Ranked[]
  select: (id: string) => void
  reproduce: CompareProps["reproduce"]
}) {
  const { row } = item
  return (
    <div className="side">
      <label className="field">
        <span>{title}</span>
        <Select value={settingId(row)} onChange={(e) => select(e.target.value)}>
          {options.map(({ row: r }) => (
            <option key={settingId(r)} value={settingId(r)}>
              {checkpointName(r.method, r.iteration)}
              {r.inverse_step ? " · 1/η = " + r.inverse_step : ""}
            </option>
          ))}
        </Select>
      </label>
      <div className="actions between">
        <small>
          Reference · {row.machine || "Base"}
          {row.training_date ? " · " + dateLabel(row.training_date) : ""}
        </small>
        <button className="text" onClick={() => reproduce(formFor(row))}>
          <Terminal size={16} /> Reproduce
        </button>
      </div>
    </div>
  )
}

function LocalCompare({ start, protocol }: { start: Form; protocol: () => void }) {
  const [f, edit] = useState(start)
  function change(k: keyof Form, v: string) {
    const patch: Partial<Form> = { [k]: v }
    if (k === "method") Object.assign(patch, { step: steps[0], iteration: v === "Base" ? "0" : "3" })
    if (k === "model" || k === "method" || k === "iteration" || k === "step") {
      Object.assign(patch, { ae2_mini_lc: "", mt_bench: "", arena_hard: "" })
    }
    edit({ ...f, ...patch })
  }
  function field(k: keyof Form, label: string, values: string[]) {
    return (
      <label className="field">
        <span>{label}</span>
        <Select value={f[k]} onChange={(e) => change(k, e.target.value)}>
          {values.map((v) => (
            <option value={v} key={v}>
              {v}
            </option>
          ))}
        </Select>
      </label>
    )
  }
  const valid = (m: Metric) => /^(?:\d+\.?\d*|\.\d+)$/.test(f[m]) && +f[m] <= (m === "mt_bench" ? 10 : 100)
  const matches = metrics.some((m) => compareRun(f, m) !== null)
  return (
    <section className="panel pad local">
      <h2>
        <LockKeyhole /> Compare my scores
      </h2>
      <p>
        Your scores stay in this tab. Compare each score with the best standard result for the same model,
        method, step size and iteration.
      </p>
      <div className="local-fields">
        {field("model", "Base model", models)}
        {field("method", "Method", [...methods].sort())}
        {!fixed(f.method) ? (
          field("step", "1/η", steps)
        ) : (
          <label className="field">
            1/η
            <input readOnly value={inverse(f.method, f.step) || "—"} />
          </label>
        )}
        {field("iteration", "Iteration", f.method === "Base" ? ["0"] : ["1", "2", "3"])}
      </div>
      <div className="local-grid local-head">
        <span>Benchmark</span>
        <span>My score</span>
        <span>Best match</span>
        <span>Difference</span>
      </div>
      {metrics.map((m) => {
        const match = compareRun(f, m)
        const error = !!f[m] && !valid(m)
        return (
          <div className="local-grid" key={m}>
            <div>
              <h3>{names[m]}</h3>
              <small>{benchmark[m].unit}</small>
            </div>
            <label className="field">
              <input
                type="text"
                inputMode="decimal"
                aria-label={"My " + names[m] + " score"}
                aria-invalid={error}
                value={f[m]}
                placeholder={m === "mt_bench" ? "0–10" : "0–100"}
                onChange={(e) => change(m, e.target.value.trim())}
              />
              {error && <span className="error">Invalid score</span>}
            </label>
            <strong>{scoreLabel(match?.best ?? null, m)}</strong>
            <Difference m={m} delta={match && valid(m) ? match.delta : null} />
          </div>
        )
      })}
      {!matches && <p className="hint">No standard checkpoint matches this configuration yet.</p>}
      <button className="text" onClick={protocol}>
        Check comparison requirements
      </button>
    </section>
  )
}

export function Compare({
  model,
  choose,
  metric,
  rank,
  pair,
  round,
  local,
  reproduce,
  protocol,
}: CompareProps) {
  const [mode, switchTo] = useState(local ? "local" : "methods")
  const [ids, pick] = useState(pair),
    [iteration, change] = useState(round)
  const list = rankResults(competition(model, iteration), metric)
  const first = list.find((r) => settingId(r.row) === ids[0]) || list[0]
  const second =
    list.find((r) => r !== first && settingId(r.row) === ids[1]) ||
    list.find((r) => r.row.method !== first.row.method && r.rank !== null) ||
    list.find((r) => r !== first)!
  const left = first.row,
    right = second.row
  const options = list
    .slice()
    .sort((a, b) => a.row.method.localeCompare(b.row.method) || +a.row.inverse_step - +b.row.inverse_step)
  return (
    <>
      <div className="toolbar">
        <div className="switch">
          <button aria-pressed={mode === "methods"} onClick={() => switchTo("methods")}>
            Two methods
          </button>
          <button aria-pressed={mode === "local"} onClick={() => switchTo("local")}>
            My local scores
          </button>
        </div>
        {mode === "methods" && (
          <ModelSwitch
            model={model}
            choose={(m) => {
              choose(m)
              pick([])
            }}
          />
        )}
      </div>
      {mode === "local" ? (
        <LocalCompare start={local || formFor(first.row)} protocol={protocol} />
      ) : (
        <>
          <section className="panel pad compare-panel">
            <div className="between actions">
              <h2>
                <GitCompareArrows /> Head to head
              </h2>
              <Select
                aria-label="Compare iteration"
                value={iteration}
                onChange={(e) => {
                  pick([settingId(left), settingId(right)])
                  change(e.target.value)
                }}
              >
                <option value="">Best iteration</option>
                {[1, 2, 3].map((i) => (
                  <option key={i} value={i}>
                    Iteration {i}
                  </option>
                ))}
              </Select>
            </div>
            <div className="sides">
              <Checkpoint
                title="Method A"
                item={first}
                options={options}
                select={(id) => pick([id, id === settingId(right) ? settingId(left) : settingId(right)])}
                reproduce={reproduce}
              />
              <Checkpoint
                title="Method B"
                item={second}
                options={options.filter((r) => r !== first)}
                select={(id) => pick([settingId(left), id])}
                reproduce={reproduce}
              />
            </div>
            <div className="actions between compare-metric">
              <span>Choose checkpoints by</span>
              <MetricSwitch
                metric={metric}
                change={(m) => {
                  pick([settingId(left), settingId(right)])
                  rank(m)
                }}
              />
            </div>
            <div className="head-grid head-label">
              <span>Benchmark</span>
              <span>Method A</span>
              <span>Method B</span>
              <span>A − B</span>
            </div>
            {metrics.map((m) => (
              <div className="head-grid" key={m}>
                <div>
                  <h3>{names[m]}</h3>
                  <small>{benchmark[m].unit}</small>
                </div>
                {[left, right].map((row, i) => (
                  <div className="bar-cell" key={i}>
                    <strong>{scoreLabel(row[m], m)}</strong>
                    <div>
                      <i style={{ width: (row[m] ?? 0) * (m === "mt_bench" ? 10 : 1) + "%" }} />
                    </div>
                  </div>
                ))}
                <Difference m={m} delta={left[m] == null || right[m] == null ? null : left[m] - right[m]} />
              </div>
            ))}
            <p className="hint">
              Each column uses one checkpoint. Differences in win rate are percentage points (pp). A dash
              means the score was unavailable.
            </p>
            <button className="text" onClick={protocol}>
              View the comparison protocol
            </button>
          </section>
        </>
      )}
    </>
  )
}
