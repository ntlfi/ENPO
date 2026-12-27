import { useEffect, useRef, type ReactNode, type SelectHTMLAttributes } from "react"
import { ChevronDown, X, Check, Copy } from "lucide-react"
import { useState } from "react"
import { colors, metrics, names, models, type Metric } from "../lib/schema"
import { checkpointName } from "../lib/results"

export function Select({
  children,
  icon,
  ...props
}: SelectHTMLAttributes<HTMLSelectElement> & { icon?: ReactNode }) {
  return (
    <span className={"select" + (icon ? " with-icon" : "")}>
      {icon}
      <select {...props}>{children}</select>
      <ChevronDown size={16} />
    </span>
  )
}
export function Method({ name, iteration }: { name: string; iteration?: string }) {
  return (
    <span className="method">
      <i style={{ backgroundColor: colors[name] || "#5261af" }} />
      {iteration ? checkpointName(name, iteration) : name}
    </span>
  )
}
export function ScoreHeaders({ metric, rank }: { metric: Metric; rank: (m: Metric) => void }) {
  return (
    <>
      {metrics.map((m) => (
        <th key={m} aria-sort={metric === m ? "descending" : undefined}>
          <button className="rank-by" aria-label={"Rank by " + names[m]} onClick={() => rank(m)}>
            {m === "ae2_mini_lc" ? "AE2 LC" : names[m]}
            {metric === m && <span aria-hidden="true"> ↓</span>}
          </button>
        </th>
      ))}
    </>
  )
}
export function Modal({
  children,
  title,
  close,
  wide = false,
}: {
  children: ReactNode
  title: string
  close: () => void
  wide?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = ref.current!
    el.showModal()
    const before = document.body.style.overflow
    document.body.style.overflow = "hidden"
    return () => {
      el.close()
      document.body.style.overflow = before
    }
  }, [])
  return (
    <dialog
      ref={ref}
      className={wide ? "wide" : ""}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) {
          const b = ref.current.getBoundingClientRect()
          if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) close()
        }
      }}
    >
      <div className="dialog-title">
        <h2>{title}</h2>
        <button className="icon" aria-label="Close" onClick={close}>
          <X size={21} />
        </button>
      </div>
      {children}
    </dialog>
  )
}
export function CopyCode({ text }: { text: string }) {
  const [state, set] = useState("")
  return (
    <div className="code">
      <pre>{text}</pre>
      <button
        className="icon"
        title="Copy command"
        aria-label="Copy command"
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(text)
            set("Copied")
          } catch {
            set("Select to copy")
          }
          setTimeout(() => set(""), 2200)
        }}
      >
        {state ? (
          <>
            {state === "Copied" && <Check size={16} />}
            {state}
          </>
        ) : (
          <Copy size={17} />
        )}
      </button>
    </div>
  )
}
export function Stats({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="stats">
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v || "—"}</dd>
        </div>
      ))}
    </dl>
  )
}

export function ModelSwitch({ model, choose }: { model: string; choose: (m: string) => void }) {
  return (
    <div className="switch">
      {models.map((m) => (
        <button key={m} aria-pressed={model === m} onClick={() => choose(m)}>
          {m}
        </button>
      ))}
    </div>
  )
}
export function MetricSwitch({ metric, change }: { metric: Metric; change: (m: Metric) => void }) {
  return (
    <div className="metric-switch">
      {metrics.map((m) => (
        <button key={m} aria-pressed={metric === m} onClick={() => change(m)}>
          {names[m]}
        </button>
      ))}
    </div>
  )
}
