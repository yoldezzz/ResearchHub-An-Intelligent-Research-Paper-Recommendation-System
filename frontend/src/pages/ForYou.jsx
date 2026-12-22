import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Legend, Loaded, PageHead, PaperList } from "../components";
import { useApp, useLoad } from "../state";

export default function ForYou() {
  const { topics } = useApp();
  const [diverse, setDiverse] = useState(false);
  const [topic, setTopic] = useState("");
  const list = useLoad(() => api("recommendations/for-you", { params: { diverse, topic } }), [diverse, topic]);
  const cold = list.data?.mode === "cold_start";
  return (<>
    <PageHead title="For you">{cold ? "You haven't saved anything yet, so these are the most saved papers in your topics. Save three to five that interest you and this list becomes personal."
      : "Ten papers chosen from what you saved and what similar researchers read."}</PageHead>
    <div className="toolbar">
      {!cold && <label className="switch"><input type="checkbox" checked={diverse} onChange={(e) => setDiverse(e.target.checked)} />More variety</label>}
      <label>Topic<select value={topic} onChange={(e) => setTopic(e.target.value)}><option value="">All topics</option>
        {[...topics].sort((a, b) => a.name.localeCompare(b.name)).map((t) => <option key={t.topic} value={t.topic}>{t.name}</option>)}</select></label>
      {cold && <Link className="btn" to="/interests">Choose your topics</Link>}
    </div>
    <Loaded from={list}>{(d) => <>
      {!cold && <Legend />}
      <PaperList key={d.papers.map((p) => p.id).join()} papers={d.papers} ranked />
      {d.order.length > 0 && <section className="order"><h2>Why the top five are in this order</h2>
        <ol>{d.order.map((line) => <li key={line}>{line}</li>)}</ol></section>}
    </>}</Loaded>
  </>);
}
