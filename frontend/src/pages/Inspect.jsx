import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Bars, Legend, Loaded, PageHead, PaperList } from "../components";
import { useLoad } from "../state";

const COLUMNS = [["content", "Content", "Papers whose text resembles theirs (TF-IDF)"], ["collaborative", "Collaborative", "Papers that fit their reading pattern (matrix factorization)"],
  ["hybrid", "Hybrid", "All signals combined: the list readers see"]];
const SIGNALS = { als: "Matrix factorization", user_knn: "User KNN", item_knn: "Item KNN", tfidf: "TF-IDF", minilm: "MiniLM" };

function Compared({ d }) {
  const ids = Object.fromEntries(COLUMNS.map(([k]) => [k, new Set(d.lists[k].map((p) => p.id))]));
  return <>
    <p className="lead">Content and collaborative agree on {d.shared_content_collaborative} of 10 papers. The hybrid keeps {d.hybrid_from_content} from content and {d.hybrid_from_collaborative} from collaborative.</p>
    <div className="compare">{COLUMNS.map(([key, name, how]) => (
      <section key={key}><h2>{name}</h2><p>{how}</p><ol>{d.lists[key].map((p) => {
        const also = COLUMNS.filter(([k]) => k !== key && ids[k].has(p.id)).map(([, n]) => n.toLowerCase());
        return <li key={p.id}><Link to={`/paper/${p.id}`}>{p.title}</Link><small>{p.topic}{also.length > 0 && <b> · also in {also.join(" and ")}</b>}</small></li>;
      })}</ol></section>))}</div></>;
}

export default function Inspect() {
  const demos = useLoad(() => api("auth/demos"), []);
  const [who, setWho] = useState("recsys");
  const [view, setView] = useState("ranking");
  const [diverse, setDiverse] = useState(false);
  const data = useLoad(() => api(`admin/inspect/${who}`, { params: { diverse } }), [who, diverse]);
  return (<>
    <PageHead title="How it decides">The full reasoning behind a list, for five anonymous researchers of the dataset. Real accounts cannot be opened here.</PageHead>
    <div className="toolbar">
      <label>Researcher<select value={who} onChange={(e) => setWho(e.target.value)}>{(demos.data ?? []).map((d) => <option key={d.key} value={d.key}>{d.name.replace(" researcher", "")}</option>)}</select></label>
      <div className="segmented" role="group" aria-label="View">{[["ranking", "Scores and order"], ["compare", "Three approaches"]].map(([k, l]) => <button key={k} aria-pressed={view === k} onClick={() => setView(k)}>{l}</button>)}</div>
      {view === "ranking" && <label className="switch"><input type="checkbox" checked={diverse} onChange={(e) => setDiverse(e.target.checked)} />More variety</label>}
    </div>
    <Loaded from={data}>{(d) => view === "compare" ? <Compared d={d.compare} /> : <>
      <div className="columns"><section><h2>1. Interests found in {d.detected.papers} papers</h2><Bars rows={d.detected.topics.map((t) => ({ label: t.name, value: t.papers }))} format={String} />
        <p className="footnote">Frequent terms: {d.detected.keywords.join(", ")}</p></section>
        <section><h2>2. Weight of each signal</h2><Bars rows={Object.entries(d.weights).map(([k, v]) => ({ label: SIGNALS[k], value: v }))} format={(v) => v.toFixed(2)} />
          <p className="footnote">Learned on validation data. They depend on how many papers the person has.</p></section></div>
      <section className="group"><h2>3. The ten best scores</h2><Legend /><PaperList key={who + diverse} papers={d.papers} ranked dismissable={false} /></section>
      {d.order.length > 0 ? <section className="order"><h2>4. Why the top five are in this order</h2><ol>{d.order.map((line) => <li key={line}>{line}</li>)}</ol></section>
        : <p className="footnote">With more variety, the order also depends on how different each paper is from the ones above it.</p>}
    </>}</Loaded>
  </>);
}
