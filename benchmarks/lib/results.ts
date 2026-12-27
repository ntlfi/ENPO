import rows from "./records.json"
import { type Metric, type Form, steps, methods, metrics, inverse, initial } from "./schema"
// Each checkpoint uses the training run's UTC start date when it was logged.
export const records = rows.filter((row) => methods.includes(row.method))
export type RecordRow = (typeof records)[number]
const calendar = new Intl.DateTimeFormat("en-US", {
  year: "numeric",
  month: "short",
  day: "numeric",
  timeZone: "UTC",
})
export function dateLabel(date?: string) {
  return date ? calendar.format(new Date(date)) : "—"
}
export function checkpointName(method: string, iteration: string) {
  if (method === "Base") return method
  return method.replaceAll(" ", "-") + "-iter" + iteration
}

// Preserve the original checkpoint so the other scores, hardware and date
// always belong to the observation that earned the rank.
export type Ranked = {
  row: RecordRow
  rank: number | null
  selectedBy: Metric | null
}

// All inputs for one setting compete, including different iterations and machines.
// For tied checkpoints keep the first (public CSV order).
export function rankResults(items: RecordRow[], metric: Metric): Ranked[] {
  const order = [metric, ...metrics.filter((m) => m !== metric)]
  const winners = new Map<string, Ranked>()
  for (const row of items) {
    const key = settingId(row)
    const previous = winners.get(key)
    // An entirely unmeasured setting still has a detail row, but never a rank.
    const selectedBy = order.find((m) => Number.isFinite(row[m])) ?? null
    if (previous) {
      if (!selectedBy) continue
      if (previous.selectedBy) {
        if (order.indexOf(selectedBy) > order.indexOf(previous.selectedBy)) continue
        if (selectedBy === previous.selectedBy && row[selectedBy]! <= previous.row[selectedBy]!) continue
      }
    }
    winners.set(key, { row, selectedBy, rank: null })
  }
  const sorted = [...winners.values()].sort(
    (a, b) =>
      a.row.model.localeCompare(b.row.model) ||
      (b.row[metric] ?? -1) - (a.row[metric] ?? -1) ||
      a.row.method.localeCompare(b.row.method) ||
      Number(a.row.inverse_step) - Number(b.row.inverse_step)
  )
  // Competition ranks (1, 2, 2, 4) restart for each model.
  let first = 0
  sorted.forEach((item, i) => {
    const prev = sorted[i - 1]
    if (!prev || item.row.model !== prev.row.model) first = i
    if (item.selectedBy === metric) {
      item.rank = i !== first && item.row[metric] === prev.row[metric] ? prev.rank : i - first + 1
    }
  })
  return sorted
}

const scoreFormat = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })
export function scoreLabel(n: number | null, m: Metric | "ae2_turbo_lc") {
  return n == null ? "—" : scoreFormat.format(n) + (m === "mt_bench" ? "" : "%")
}

export function resultExport({ row, rank, selectedBy }: Ranked, metric: Metric) {
  return {
    rank,
    ranked_by: metric,
    model: row.model,
    method: checkpointName(row.method, row.iteration),
    inverse_step: row.inverse_step,
    iteration: row.iteration,
    ae2_mini_lc: row.ae2_mini_lc,
    mt_bench: row.mt_bench,
    arena_hard: row.arena_hard,
    training_date: row.training_date,
    machine: row.machine,
    source: "Reference",
    tau: row.tau,
    ae2_turbo_lc: row.ae2_turbo_lc,
    selected_by: selectedBy,
  }
}

export function stat(rows: RecordRow[], m: Metric) {
  const vals = rows.map((r) => r[m]).filter((v): v is number => v !== null)
  const count = vals.length
  if (!count) return null
  const mean = vals.reduce((a, b) => a + b, 0) / count
  const sd = count > 1 ? Math.sqrt(vals.reduce((s, x) => s + (x - mean) ** 2, 0) / (count - 1)) : null
  return { mean, sd, count }
}
export const matches = (model: string, method: string, step: string, i: number) =>
  records.filter(
    (r) =>
      r.model === model &&
      r.method === method &&
      r.inverse_step === inverse(method, step) &&
      +r.iteration === i
  )
export function settingId(row: RecordRow) {
  return JSON.stringify([row.model, row.method, row.inverse_step])
}

export function competition(model: string, round = "") {
  return records.filter(
    (row) => row.model === model && (!round || row.method === "Base" || row.iteration === round)
  )
}

export function formFor(entry: RecordRow): Form {
  return {
    ...initial,
    model: entry.model,
    method: entry.method,
    iteration: entry.iteration,
    step: steps.includes(entry.inverse_step) ? entry.inverse_step : steps[0],
    seed: /^\d+$/.test(entry.run) ? entry.run : initial.seed,
  }
}

export function compareRun(d: Form, m: Metric) {
  const rows = matches(d.model, d.method, d.step, +d.iteration).filter((r) => r[m] != null)
  if (!rows.length) return null
  const best = Math.max(...rows.map((r) => r[m]!))
  return { best, delta: +d[m] - best }
}
export function series(model: string, m: Metric, step = steps[0]) {
  const base = matches(model, "Base", "", 0)[0][m]!
  return methods
    .map((method) => {
      const groups = [0, 1, 2, 3].map((i) =>
        matches(model, i === 0 || method === "Base" ? "Base" : method, step, method === "Base" ? 0 : i)
      )
      const points = groups.map((g) => stat(g, m))
      return { method, points, groups, final: points[3]?.mean ?? -1, base }
    })
    .filter((s) => s.final !== -1)
    .sort((a, b) => b.final - a.final)
}
export type Series = ReturnType<typeof series>[number]
export function exportRows(rows: object[], filename: string) {
  if (!rows.length) return
  function escapeCsv(x: unknown) {
    const raw = String(x ?? "")
    const clean = /^[\s]*[=+\-@\t\r]/.test(raw) ? "'" + raw : raw
    return '"' + clean.replaceAll('"', '""') + '"'
  }
  const keys = Object.keys(rows[0])
  const csv = [
    keys.join(","),
    ...rows.map((o) => keys.map((k) => escapeCsv((o as Record<string, unknown>)[k])).join(",")),
  ].join("\r\n")
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }))
  const a = document.createElement("a")
  a.href = url
  a.download = filename + ".csv"
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
