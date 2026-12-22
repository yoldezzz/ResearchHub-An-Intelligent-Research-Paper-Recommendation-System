import { useState } from "react";
import { api } from "../api";
import { Bars, Loaded, PageHead } from "../components";
import { ROLES } from "../looks";
import { useLoad } from "../state";

const NAMES = { hybrid_adaptive: "Adaptive hybrid", als: "Matrix factorization", lightgcn: "LightGCN", user_knn: "User KNN", item_knn: "Item KNN",
  content_tags: "TF-IDF + tags", minilm: "MiniLM", content: "TF-IDF", specter: "SPECTER", popularity: "Popularity" };
const METRICS = [["ndcg", "NDCG", "NDCG@10: are the right papers found, and near the top?"], ["precision", "Precision", "Precision@10: share of the ten papers that the researcher had really saved."],
  ["recall", "Recall", "Recall@10: share of the researcher's hidden papers found in the ten."], ["map", "MAP", "MAP@10: quality of the ranking, averaged over researchers."],
  ["mrr", "MRR", "MRR@10: how high the first correct paper is. 0.5 means second place."], ["coverage", "Coverage", "Share of all papers recommended to at least one researcher."],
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
            <div key={k}><dt>{l}</dt><dd>{num(d.usage[k])}</dd></div>)}</dl>
          {Object.keys(d.usage.roles).length > 0 && <Bars rows={Object.entries(d.usage.roles).map(([k, value]) => ({ label: ROLES.find(([r]) => r === k)[1], value }))} format={String} />}</section>
        <section className="group"><h2>Models compared</h2>
          <div className="segmented" role="group" aria-label="Measure">{METRICS.map(([k, l]) => <button key={k} aria-pressed={metric === k} onClick={() => setMetric(k)}>{l}</button>)}</div>
          <p>{about}</p><Bars rows={rows} highlight="hybrid_adaptive" format={metric === "coverage" ? pct : (v) => v.toFixed(metric === "novelty_bits" ? 2 : 3)} /></section>
        <section className="group"><h2>What this means</h2><ul className="findings">
          <li><b>Best accuracy:</b> the adaptive hybrid. It wins on all five accuracy measures.</li><li><b>Widest coverage:</b> item KNN reaches {pct(d.quality.item_knn.coverage)} of the papers; the hybrid {pct(d.quality.hybrid_adaptive.coverage)}.</li>
          <li><b>Least obvious papers:</b> the text models. They can also recommend a paper nobody has saved, but they are less accurate.</li><li><b>Price of the hybrid:</b> {d.speed.hybrid_full.median_ms} ms and {d.speed.hybrid_full.memory_mb} MB, against {d.speed.als.median_ms} ms and {d.speed.als.memory_mb} MB for matrix factorization alone.</li></ul></section>
        <section className="group"><h2>Speed, throughput and memory</h2><div className="scroll"><table><thead><tr><th>Model</th><th>One request</th><th>Researchers per second</th><th>Memory</th><th>Training</th></tr></thead>
          <tbody>{speed.map(([k, n]) => <tr key={k}><td>{n}</td><td>{d.speed[k].median_ms} ms</td><td>{num(Math.round(d.speed[k].users_per_second_batched))}</td><td>{d.speed[k].memory_mb} MB</td><td>{d.speed[k].fit_seconds} s</td></tr>)}</tbody></table></div></section>
        <section className="group"><h2>Scalability</h2><p>The same models trained on a quarter, a half and all of the data.</p><div className="scroll"><table><thead><tr><th>Model</th><th>Researchers</th><th>Papers</th><th>One request</th><th>Memory</th><th>Training</th></tr></thead>
          <tbody>{["als", "item_knn", "user_knn"].flatMap((m) => d.scale.filter((x) => x.model === m)).map((x) => <tr key={x.model + x.share}><td>{NAMES[x.model]}</td><td>{num(x.users)}</td><td>{num(x.papers)}</td><td>{x.median_ms} ms</td><td>{x.memory_mb} MB</td><td>{x.fit_seconds} s</td></tr>)}</tbody></table></div></section>
      </>;
    }}</Loaded>
  </>);
}
