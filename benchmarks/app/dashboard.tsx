import { useEffect, useState } from "react"
import { BookOpen, Code2, Terminal, GitCompareArrows, Trophy } from "lucide-react"
import { Leaderboard, Protocol } from "./charts"
import { Reproduce } from "./reproduce"
import { Compare } from "./compare"
import { initial, models, metrics, repository, type Metric, type Form } from "../lib/schema"

const sections = ["Leaderboard", "Compare", "Reproduce"]
const tabs = [Trophy, GitCompareArrows, Terminal]
const hashes = ["#results", "#compare", "#reproduce"]
const headings = ["Nash learning benchmarks", "Compare results", "Reproduce locally"]
const intros = [
  "Compare game-theoretic post-training methods for language models.",
  "Compare checkpoints side by side or check your own scores locally.",
  "Configure a training command for your machine, then evaluate the checkpoint.",
]

export default function Dashboard() {
  const [page, setPage] = useState(0),
    [model, choose] = useState(models[0])
  const [metric, rank] = useState<Metric>(metrics[0]),
    [info, show] = useState(false)
  const [recipe, configure] = useState<Form>(initial),
    [trial, local] = useState<Form | null>(null)
  const [pair, setPair] = useState<string[]>([]),
    [round, setRound] = useState("")
  function protocol() {
    show(true)
  }
  function go(i: number) {
    location.hash = hashes[i]
    setPage(i)
    window.scrollTo(0, 0)
  }
  function compare(ids: string[] = [], iteration = "") {
    local(null)
    setPair(ids)
    setRound(iteration)
    go(1)
  }
  function reproduce(f: Form) {
    configure(f)
    choose(f.model)
    go(2)
  }
  function myScores(f: Form) {
    setRound("")
    setPair([])
    local(f)
    choose(f.model)
    go(1)
  }
  useEffect(() => {
    function change() {
      setPage(location.hash === "#environment" ? 2 : Math.max(0, hashes.indexOf(location.hash)))
      window.scrollTo(0, 0)
    }
    change()
    window.addEventListener("hashchange", change)
    return () => window.removeEventListener("hashchange", change)
  }, [])
  return (
    <>
      <header>
        <div className="wrap-all nav">
          <a className="brand" href="#results">
            <img alt="" src="./favicon.svg" height="37" width="37" />
            NashBench
          </a>
          <nav>
            {sections.map((name, i) => {
              const Icon = tabs[i]
              return (
                <a
                  key={name}
                  aria-current={i === page ? "page" : undefined}
                  href={hashes[i]}
                  onClick={() => {
                    if (i === 2 && page !== 2) configure({ ...initial, model })
                    if (i === 1 && page !== 1) {
                      local(null)
                      setPair([])
                      setRound("3")
                    }
                  }}
                >
                  <Icon size={16} />
                  {name}
                </a>
              )
            })}
          </nav>
          <div className="right">
            <a className="btn primary" href={repository} target="_blank" rel="noreferrer">
              <Code2 size={18} />
              ENPO on GitHub
            </a>
          </div>
        </div>
      </header>
      <main className="wrap-all">
        <div className="hero">
          <div className="art" aria-hidden="true" />
          <div className="hero-inner">
            <h1>{headings[page]}</h1>
            <p>{intros[page]}</p>
          </div>
        </div>
        {page === 0 ? (
          <Leaderboard {...{ model, choose, metric, rank, reproduce, compare, protocol }} local={myScores} />
        ) : page === 1 ? (
          <Compare {...{ model, choose, metric, rank, pair, round, reproduce, protocol }} local={trial} />
        ) : (
          <Reproduce start={recipe} compare={myScores} />
        )}
      </main>
      <footer className="wrap-all">
        <span>NashBench · Preference learning</span>
        <div>
          <a href="https://arxiv.org/pdf/2606.01382" target="_blank" rel="noreferrer">
            ICLR 2027 paper
          </a>
          <button onClick={protocol}>
            <BookOpen size={15} /> Comparison protocol
          </button>
          <a href="./benchmarks.csv" download="nashbench-reference.csv">
            Reference data
          </a>
        </div>
      </footer>
      {info && <Protocol close={() => show(false)} />}
    </>
  )
}
