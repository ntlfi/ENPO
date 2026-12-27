import { build } from "esbuild"
import { readFile, writeFile, copyFile, mkdir } from "node:fs/promises"
import { createElement } from "react"
import { renderToString } from "react-dom/server"
import { createHash } from "node:crypto"

const out = "../_site"
const options = {
  bundle: true,
  jsx: "automatic",
  write: false,
  define: { "process.env.NODE_ENV": '"production"' },
}
await mkdir(out, { recursive: true })
for (const file of ["favicon.svg", "flow.svg", "inter.woff2", "Inter-LICENSE.txt"]) {
  await copyFile("public/" + file, out + "/" + file)
}

// Render the same leaderboard into HTML for link previews and readers without JS.
await build({
  ...options,
  entryPoints: ["app/dashboard.tsx"],
  platform: "node",
  packages: "external",
  format: "esm",
  write: true,
  outfile: "node_modules/.cache/nashbench.mjs",
})
const { default: Dashboard } = await import("./node_modules/.cache/nashbench.mjs")
const html = renderToString(createElement(Dashboard))
const client = await build({
  ...options,
  entryPoints: ["app/index.tsx"],
  platform: "browser",
  target: "es2020",
  minify: true,
})
const js = client.outputFiles[0].text
const css = await readFile("app/globals.css", "utf8")
const hash = (s) => createHash("sha256").update(s).digest("hex").slice(0, 12)
const script = "nashbench-" + hash(js) + ".js"
const style = "nashbench-" + hash(css) + ".css"
await writeFile(out + "/" + script, js)
await writeFile(out + "/" + style, css)
const licenses = await Promise.all(
  ["react", "react-dom", "scheduler", "lucide-react"].map(
    async (name) => name + "\n" + (await readFile("node_modules/" + name + "/LICENSE", "utf8"))
  )
)
await writeFile(out + "/licenses.txt", licenses.join("\n\n"))
await writeFile(
  out + "/index.html",
  `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self'; connect-src 'none'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; form-action 'none'">
  <title>NashBench · Nash learning benchmarks</title>
  <meta name="description" content="Compare game-theoretic language model post-training methods across AlpacaEval 2, MT-Bench and Arena-Hard. Explore the ENPO reference checkpoints and reproduce them locally.">
  <link rel="icon" href="./favicon.svg">
  <link rel="license" href="./licenses.txt">
  <link rel="stylesheet" href="./${style}">
  <script defer src="./${script}"></script>
</head>
<body>
  <noscript>Enable JavaScript to change rankings, compare methods and configure training.</noscript>
  <div id="root">${html}</div>
</body>
</html>
`
)
