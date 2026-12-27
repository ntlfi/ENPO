# NashBench

The [public leaderboard](https://ntlfi.github.io/ENPO/) runs entirely in the
browser. It has no submission endpoint. Scores entered in **My local scores**
stay in the current tab.

Use Node.js 24, npm and Python 3. From this directory, run

```sh
npm ci --ignore-scripts
npm run build
python3 -m http.server 8000 --bind 127.0.0.1 --directory ../_site
```

Open [the preview](http://127.0.0.1:8000/). The build reads
[`results/benchmarks.csv`](../results/benchmarks.csv) and joins the UTC
training dates and hardware from [`training.csv`](training.csv). A dash
indicates a missing value. Ablation rows are excluded. The reference CSV
includes all eligible checkpoints. **Export CSV** downloads the filtered
leaderboard and its selected checkpoints.

GitHub Pages rebuilds the site after changes to the benchmark data or this
directory on `main`. The standalone Python report remains available as an
offline summary.
