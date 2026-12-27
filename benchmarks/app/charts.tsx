import { useState } from "react"
import {
  Download,
  SlidersHorizontal,
  GitCompareArrows,
  Terminal,
  BookOpen,
  ClipboardList,
  Layers3,
} from "lucide-react"
import { Method, Modal, Select, Stats, ScoreHeaders, MetricSwitch, ModelSwitch } from "./common"
import { Evaluation } from "./reproduce"
import {
  series,
  records,
  rankResults,
  resultExport,
  scoreLabel,
  settingId,
  formFor,
  competition,
  checkpointName,
  dateLabel,
  exportRows,
  type Series,
  type RecordRow,
} from "../lib/results"
import { models, colors, metrics, names, steps, type Metric, type Form, repository } from "../lib/schema"

const labels = ["Base", "Iteration 1", "Iteration 2", "Iteration 3"]
function Trajectory({ data, metric, pick }: { data: Series[]; metric: Metric; pick: (s: Series) => void }) {
  const [focus, setFocus] = useState(-1)
  const [emphasis, highlight] = useState("")
  const vals = data.flatMap((s) => s.points.flatMap((p) => (p ? [p.mean] : [])))
  const min = Math.min(...vals),
    max = Math.max(...vals)
  const unit =
    metric === "mt_bench"
      ? max - min > 1
        ? 0.5
        : 0.25
      : max - min > 24
        ? 10
        : max - min > 13
          ? 5
          : max - min > 8
            ? 4
            : 2
  const low = Math.floor((min - 0.05 * unit) / unit) * unit,
    high = Math.ceil((max + 0.05 * unit) / unit) * unit
  const ticks = Array.from({ length: Math.round((high - low) / unit) + 1 }, (_, i) => high - i * unit)
  const y = (v: number) => (100 * (high - v)) / (high - low)
  const fmt = (v: number) => (metric === "mt_bench" ? v.toFixed(2) : v + "%")
  const pos = (el: HTMLDivElement, x: number) =>
    Math.max(0, Math.min(3, Math.round((3 * (x - el.getBoundingClientRect().left)) / el.clientWidth)))
  return (
    <div className="chart">
      <div
        className="plot"
        tabIndex={0}
        role="group"
        aria-label={names[metric] + " by iteration. Use the left and right keys to read scores."}
        onMouseMove={(e) => setFocus(pos(e.currentTarget, e.clientX))}
        onMouseLeave={() => setFocus(-1)}
        onTouchStart={(e) => setFocus(pos(e.currentTarget, e.touches[0].clientX))}
        onFocus={() => setFocus(3)}
        onBlur={() => setFocus(-1)}
        onKeyDown={(e) => {
          if (["ArrowLeft", "ArrowRight", "Escape"].includes(e.key)) {
            e.preventDefault()
            setFocus(
              e.key === "Escape" ? -1 : Math.max(0, Math.min(3, focus + (e.key === "ArrowRight" ? 1 : -1)))
            )
          }
        }}
      >
        {ticks.map((t) => (
          <div key={t} className="gridline" style={{ top: y(t) + "%" }}>
            <span>{fmt(t)}</span>
          </div>
        ))}
        {labels.map((n, i) => (
          <div className={"x-mark x" + i} key={n} style={{ left: (i / 3) * 100 + "%" }}>
            {n}
          </div>
        ))}
        <svg viewBox="0 0 600 200" preserveAspectRatio="none" aria-hidden="true" className="lines">
          {focus >= 0 && (
            <line
              x1={focus * 200}
              x2={focus * 200}
              y1={0}
              y2={200}
              stroke="#cec8f3"
              vectorEffect="non-scaling-stroke"
              strokeDasharray="3 4"
            />
          )}
          {data
            .slice()
            .reverse()
            .map((s) => (
              <polyline
                key={s.method}
                fill="none"
                stroke={colors[s.method]}
                opacity={emphasis && emphasis !== s.method ? 0.16 : 1}
                vectorEffect="non-scaling-stroke"
                strokeWidth={s.method === "Base" ? 1.5 : 2.5}
                strokeDasharray={s.method === "Base" ? "5 5" : undefined}
                strokeLinejoin="round"
                strokeLinecap="round"
                points={s.points.flatMap((p, i) => (p ? [i * 200 + "," + y(p.mean) * 2] : [])).join(" ")}
              />
            ))}
        </svg>
        {data
          .slice()
          .reverse()
          .map((s) =>
            s.points.map((p, i) =>
              p && (i === 0) === (s.method === "Base") ? (
                <span
                  key={s.method + i}
                  className={"dot" + (focus === i ? " active" : "")}
                  style={{
                    left: (i / 3) * 100 + "%",
                    top: y(p.mean) + "%",
                    background: colors[s.method],
                    opacity: emphasis && emphasis !== s.method && i ? 0.22 : 1,
                  }}
                />
              ) : null
            )
          )}
        {focus >= 0 && (
          <div
            className="tooltip"
            role="status"
            style={{ [focus < 2 ? "left" : "right"]: focus === 1 || focus === 2 ? "28%" : "3%" }}
          >
            <b>{labels[focus]}</b>
            {data.map((s) =>
              s.points[focus] && (focus > 0 || s.method === "Base") ? (
                <div key={s.method}>
                  <Method name={s.method} />
                  <strong>{scoreLabel(s.points[focus]!.mean, metric)}</strong>
                </div>
              ) : null
            )}
          </div>
        )}
      </div>
      <div className="legend">
        {data.map((s) => (
          <button
            key={s.method}
            onClick={() => pick(s)}
            onMouseEnter={() => highlight(s.method)}
            onMouseLeave={() => highlight("")}
            onFocus={() => highlight(s.method)}
            onBlur={() => highlight("")}
          >
            <i className={s.method === "Base" ? "dashed" : ""} style={{ color: colors[s.method] }} />
            {s.method}
          </button>
        ))}
      </div>
    </div>
  )
}

export function Protocol({ close }: { close: () => void }) {
  return (
    <Modal wide title="Comparison protocol" close={close}>
      <div className="body">
        <h3>One model, one benchmark</h3>
        <p>
          Each method and inverse step size (1/η) earns one entry. Choose a fixed iteration to compare
          checkpoints after the same number of updates. Best iteration selects the highest recorded score
          across iterations. The other columns always describe that checkpoint. Unmeasured scores have no
          rank.
        </p>
        <h3>Training conditions</h3>
        <Stats
          items={[
            ["Dataset", "HuggingFaceH4/ultrafeedback_binarized"],
            ["Reward model", "Skywork-Reward-V2-Llama-3.1-8B-40M"],
            ["Prompts", "20,000 fresh prompts per iteration"],
            ["Global batch", "128 pairs"],
            ["Learning rate", "1e-6 · one epoch per update"],
            ["Sampling", "Temperature 0.7 · top-p 0.9"],
            ["Llama token limits", "512 new · 1,024 training"],
            ["Qwen3 token limits", "1,024 new · 2,048 training · thinking off"],
          ]}
        />
        <p>
          Hardware and CUDA versions may differ. Prompt budgets match, but compute and sampling costs differ.
          Over three iterations, Llama DENPO generates 600,000 responses and scores 360,000. Qwen DENPO
          generates 480,000 and scores 360,000. The other built-in training methods generate and score 480,000
          each.
        </p>
        <h3>Evaluation with GPT-4o mini</h3>
        <Evaluation />
        <h3>Interpreting the ranking</h3>
        <p>
          These are best observed scores. Llama DENPO learner and INPO have three trials per setting, compared
          with one for the other reference methods and Qwen. More trials give more chances to score highly.
          Small differences may reflect sampling noise. Exact ties share a rank. For ties within a setting,
          the first checkpoint in the reference data takes priority.
        </p>
        <p>
          Reference scores come from the{" "}
          <a
            className="text"
            target="_blank"
            rel="noreferrer"
            href={repository + "/blob/main/results/benchmarks.csv"}
          >
            public benchmark dataset
          </a>
          . The base model is the untrained comparison. The leaderboard shows the best observed checkpoint for
          each setting. Training curves show the mean across trials.
        </p>
      </div>
    </Modal>
  )
}

export type BoardProps = {
  model: string
  choose: (m: string) => void
  metric: Metric
  rank: (m: Metric) => void
  reproduce: (f: Form) => void
  protocol: () => void
  compare: (pair: string[], round: string) => void
  local: (f: Form) => void
}

export function Leaderboard({
  model,
  choose,
  metric,
  rank,
  reproduce,
  compare,
  protocol,
  local,
}: BoardProps) {
  const [record, detail] = useState<RecordRow | null>(null),
    [group, pick] = useState<Series | null>(null)
  const [method, filter] = useState(""),
    [round, iteration] = useState("")
  const [selected, check] = useState<string[]>([])
  const [setting, setSetting] = useState(steps[0])
  const step = model === models[0] ? setting : steps[0]
  const data = series(model, metric, step)
  const candidates = competition(model, round)
  const entries = rankResults(candidates, metric)
  const choices = Array.from(new Set(entries.map((r) => r.row.method))).sort()
  const shown = entries.filter((e) => !method || e.row.method === method)
  const available = selected.filter((id) => entries.some((e) => settingId(e.row) === id))
  const history = record
    ? records.filter(
        (r) => r.model === model && r.method === record.method && r.inverse_step === record.inverse_step
      )
    : []
  function changeFilter() {
    check([])
    filter("")
  }
  function toggle(id: string) {
    check(available.includes(id) ? available.filter((k) => k !== id) : [...available.slice(-1), id])
  }
  function exportTable() {
    exportRows(
      shown.map((item) => resultExport(item, metric)),
      "nashbench-" + model + "-" + metric + "-" + (round || "best")
    )
  }
  return (
    <>
      <div className="toolbar">
        <ModelSwitch
          model={model}
          choose={(m) => {
            choose(m)
            changeFilter()
          }}
        />
        <div className="actions">
          <button className="btn" onClick={protocol}>
            <ClipboardList size={17} />
            Protocol
          </button>
          <button className="btn" onClick={exportTable} disabled={!shown.length}>
            <Download size={16} />
            Export CSV
          </button>
        </div>
      </div>
      <section className="panel results-table main-table">
        <div className="table-top">
          <MetricSwitch metric={metric} change={rank} />
          <div className="actions">
            <Select
              aria-label="Method filter"
              icon={<SlidersHorizontal size={15} />}
              value={method}
              onChange={(e) => filter(e.target.value)}
            >
              <option value="">All methods</option>
              {choices.map((m) => (
                <option key={m}>{m}</option>
              ))}
            </Select>
            <Select
              aria-label="Training iteration"
              value={round}
              onChange={(e) => {
                iteration(e.target.value)
                changeFilter()
              }}
            >
              <option value="">Best iteration</option>
              {[1, 2, 3].map((i) => (
                <option key={i} value={i}>
                  Iteration {i}
                </option>
              ))}
            </Select>
            <button className="btn small compare-btn" onClick={() => compare(available, round)}>
              <GitCompareArrows size={17} /> Compare{available.length ? " (" + available.length + ")" : ""}
            </button>
          </div>
        </div>
        <div className="scroll">
          <table aria-label="Method leaderboard">
            <thead>
              <tr>
                <th aria-label="Select for comparison" />
                <th>Rank</th>
                <th>Method</th>
                <th title="Inverse step size">1/η</th>
                <ScoreHeaders metric={metric} rank={rank} />
                <th>Training date</th>
                <th>Machine</th>
                <th aria-label="Reproduce" />
              </tr>
            </thead>
            <tbody>
              {shown.map(({ row: r, rank: place }) => {
                const id = settingId(r)
                const title =
                  checkpointName(r.method, r.iteration) + (r.inverse_step ? " · 1/η = " + r.inverse_step : "")
                return (
                  <tr key={id} className={available.includes(id) ? "picked" : ""} onClick={() => detail(r)}>
                    <td onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        aria-label={"Compare " + title}
                        checked={available.includes(id)}
                        onChange={() => toggle(id)}
                      />
                    </td>
                    <td className="position">
                      <span data-rank={place}>{place ?? "—"}</span>
                    </td>
                    <td>
                      <button className="plain" aria-label={title}>
                        <Method name={r.method} iteration={r.iteration} />
                      </button>
                    </td>
                    <td className="inverse-step">{r.inverse_step || "—"}</td>
                    {metrics.map((m) => (
                      <td className={metric === m ? "rank-score" : ""} key={m}>
                        {metric === m && r[m] != null && (
                          <span className="meter" aria-hidden="true">
                            <i style={{ width: r[m]! * (m === "mt_bench" ? 10 : 1) + "%" }} />
                          </span>
                        )}
                        <span>{scoreLabel(r[m], m)}</span>
                      </td>
                    ))}
                    <td>{dateLabel(r.training_date)}</td>
                    <td>{r.machine || "—"}</td>
                    <td>
                      <button
                        aria-label={"Reproduce " + title}
                        title="Reproduce locally"
                        className="icon"
                        onClick={(e) => {
                          e.stopPropagation()
                          reproduce(formFor(r))
                        }}
                      >
                        <Terminal size={17} />
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {!shown.length && (
          <div className="empty">
            No matching results.{" "}
            <button
              className="text"
              onClick={() => {
                changeFilter()
                iteration("")
              }}
            >
              Reset filters
            </button>
          </div>
        )}
        <div className="table-note">
          <span>
            {shown.length} entries · Best {names[metric]} per method and 1/η. Ranks use unrounded scores.
          </span>
          <button className="text" onClick={protocol}>
            How ranking works
          </button>
        </div>
      </section>
      <div className="panels">
        <section className="panel trajectory">
          <div className="panel-title">
            <h2>Training progress</h2>
            {model === models[0] && (
              <Select
                aria-label="Inverse step size for training curves"
                value={step}
                onChange={(e) => setSetting(e.target.value)}
              >
                {steps.map((s) => (
                  <option value={s} key={s}>
                    1/η = {s}
                  </option>
                ))}
              </Select>
            )}
          </div>
          <p className="sub">Mean {names[metric]} · Reference checkpoints</p>
          <Trajectory key={model + metric + step} data={data} metric={metric} pick={pick} />
        </section>
        <section className="panel pad">
          <h2>
            <Layers3 /> Shared conditions
          </h2>
          <Stats
            items={[
              ["Dataset", "UltraFeedback"],
              ["Reward model", "Skywork Reward V2 · 8B"],
              ["Prompts per iteration", "20,000"],
              ["Global batch", "128 pairs"],
              ["Benchmark judge", "GPT-4o mini"],
            ]}
          />
          <p>
            Use a fixed iteration to match training budgets. The chart averages all available reference trials
            at the chosen step size.
          </p>
          <button className="text" onClick={protocol}>
            <BookOpen size={16} /> Read the protocol
          </button>
        </section>
      </div>
      {group && (
        <Modal title={group.method} close={() => pick(null)}>
          <div className="body">
            <p>
              {model} · {names[metric]}
              {group.groups[3][0]?.inverse_step && " · 1/η = " + group.groups[3][0].inverse_step}
            </p>
            <div className="scroll">
              <table className="compact">
                <thead>
                  <tr>
                    <th>Checkpoint</th>
                    <th>Mean</th>
                    <th>Sample SD</th>
                    <th>Trials</th>
                  </tr>
                </thead>
                <tbody>
                  {group.points.map((p, i) =>
                    i && group.method === "Base" ? null : (
                      <tr key={i}>
                        <td>{labels[i]}</td>
                        <td>{scoreLabel(p?.mean ?? null, metric)}</td>
                        <td>{p?.sd?.toFixed(2) ?? "—"}</td>
                        <td>{p?.count ?? "—"}</td>
                      </tr>
                    )
                  )}
                </tbody>
              </table>
            </div>
            <h3>Final checkpoint by seed</h3>
            {group.groups[3].map((r) => (
              <button
                key={r.run}
                className="detail-line"
                onClick={() => {
                  pick(null)
                  detail(r)
                }}
              >
                <span>
                  {r.run === "base"
                    ? "Base model"
                    : r.run === "original"
                      ? "Original, unseeded"
                      : "Seed " + r.run}
                </span>
                <b>{scoreLabel(r[metric], metric)}</b>
              </button>
            ))}
          </div>
        </Modal>
      )}
      {record && (
        <Modal title="Reference checkpoint" close={() => detail(null)}>
          <div className="body">
            <h3>
              <Method name={record.method} iteration={record.iteration} />
            </h3>
            <p>{model}</p>
            {history.length > 1 && (
              <label className="field history">
                <span>Checkpoint history</span>
                <Select value={history.indexOf(record)} onChange={(e) => detail(history[+e.target.value])}>
                  {history.map((r, i) => (
                    <option key={i} value={i}>
                      {labels[+r.iteration]}
                      {r.inverse_step ? " · 1/η " + r.inverse_step : ""} ·{" "}
                      {r.run === "original" ? "Original" : "Seed " + r.run} · {scoreLabel(r[metric], metric)}
                    </option>
                  ))}
                </Select>
              </label>
            )}
            <Stats
              items={[
                ["Training date", dateLabel(record.training_date)],
                ["Machine", record.machine],
                ["Seed", record.run === "original" ? "Unseeded" : record.run === "base" ? "—" : record.run],
                ["Inverse step · 1/η", record.inverse_step],
                ["KL coefficient · τ", record.tau],
                ...metrics.map((m) => [names[m], scoreLabel(record[m], m)] as [string, string]),
              ]}
            />
            <div className="actions between">
              <button
                className="btn"
                onClick={() => {
                  detail(null)
                  local(formFor(record))
                }}
              >
                Compare my scores
              </button>
              <button
                className="btn primary"
                onClick={() => {
                  detail(null)
                  reproduce(formFor(record))
                }}
              >
                <Terminal size={17} />
                Reproduce locally
              </button>
            </div>
          </div>
        </Modal>
      )}
    </>
  )
}
