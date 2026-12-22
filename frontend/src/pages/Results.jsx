import { useState } from "react";
import { api } from "../api";
import { Bars, Loaded, PageHead } from "../components";
import { useLoad } from "../state";

const NAMES = { hybrid_adaptive: "Adaptive hybrid", als: "Matrix factorization", lightgcn: "LightGCN", user_knn: "User KNN", item_knn: "Item KNN",
  content_tags: "TF-IDF + tags", minilm: "MiniLM", content: "TF-IDF", specter: "SPECTER", popularity: "Popularity" };
const METRICS = [["ndcg", "Accuracy", "NDCG@10: are the right papers found, and near the top?"], ["coverage", "Coverage", "Share of all papers recommended to at least one researcher."],
  ["diversity", "Diversity", "How different the ten papers are from each other. High alone is not good: popularity is diverse but inaccurate."],
  ["novelty_bits", "Novelty", "Higher when the papers are less widely known, in bits."]];
const num = (n) => n.toLocaleString("en");
const pct = (v) => `${(100 * v).toFixed(1)}%`;

export default function Results() {
  const data = useLoad(() => api("admin/dashboard"), []);
  const [metric, setMetric] = useState("ndcg");
  const [, , about] = METRICS.find(([k]) => k === metric);
  return (<>
    <PageHead title="Results">How well the models work, measured on bookmarks they never saw.</PageHead>
    <Loaded from={data}>{(d) => {
      const best = d.quality.hybrid_adaptive.ndcg, second = d.quality.als.ndcg;
      const rows = Object.keys(NAMES).filter((k) => d.quality[k]).map((k) => ({ key: k, label: NAMES[k], value: d.quality[k][metric] })).sort((a, b) => b.value - a.value);
      const speed = [["user_knn", "User KNN"], ["item_knn", "Item KNN"], ["als", "Matrix factorization"], ["tfidf", "TF-IDF"], ["minilm", "MiniLM"], ["hybrid_full", "Full hybrid"]];
      return <>
        <dl className="tiles"><div><dt>Researchers</dt><dd>{num(d.dataset.users)}</dd></div><div><dt>Papers</dt><dd>{num(d.dataset.papers)}</dd></div>
          <div><dt>Bookmarks</dt><dd>{num(d.dataset.bookmarks)}</dd></div><div><dt>Hybrid gain over the best single model</dt><dd>+{(100 * (best / second - 1)).toFixed(1)}%</dd></div></dl>
        <section className="group"><h2>Use of the website</h2><p>Totals for readers. Demo profiles are not counted, and individual activity is never shown.</p>
          <dl className="tiles">{[["accounts", "Accounts"], ["saved", "Papers saved"], ["liked", "Likes"], ["watchlist", "On watchlists"], ["dismissed", "Not interested"]].map(([k, l]) =>
            <div key={k}><dt>{l}</dt><dd>{num(d.usage[k])}</dd></div>)}</dl></section>
        <section className="group"><h2>Models compared</h2>
          <div className="segmented" role="group" aria-label="Measure">{METRICS.map(([k, l]) => <button key={k} aria-pressed={metric === k} onClick={() => setMetric(k)}>{l}</button>)}</div>
          <p>{about}</p><Bars rows={rows} highlight="hybrid_adaptive" format={metric === "coverage" ? pct : (v) => v.toFixed(metric === "novelty_bits" ? 2 : 3)} /></section>
        <section className="group"><h2>What a new user needs to give</h2><p>NDCG@10 for {d.cold_start.new_researchers} researchers kept out of training.</p>
          <Bars rows={["popular papers", "picks 3 topics", "saves 1 paper", "saves 3 papers", "saves 5 papers", "full history"].map((k) => ({ label: k[0].toUpperCase() + k.slice(1), value: d.cold_start.results[k].ndcg }))} /></section>
        <section className="group"><h2>Speed and memory</h2><div className="scroll"><table><thead><tr><th>Model</th><th>One request</th><th>Memory</th><th>Training</th></tr></thead>
          <tbody>{speed.map(([k, n]) => <tr key={k}><td>{n}</td><td>{d.speed[k].median_ms} ms</td><td>{d.speed[k].memory_mb} MB</td><td>{d.speed[k].fit_seconds} s</td></tr>)}</tbody></table></div></section>
        <section className="group"><h2>Most saved papers</h2><Bars rows={d.dataset.most_bookmarked.slice(0, 6).map((p) => ({ label: p.title, value: p.bookmarks }))} format={(v) => String(v)} /></section>
      </>;
    }}</Loaded>
  </>);
}
