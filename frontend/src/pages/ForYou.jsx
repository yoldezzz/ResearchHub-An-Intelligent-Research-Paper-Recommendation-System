import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperList } from "../components";
import { useApp, useLoad } from "../state";

export default function ForYou() {
  const { topics } = useApp();
  const [diverse, setDiverse] = useState(false);
  const [topic, setTopic] = useState("");
  const list = useLoad(() => api("recommendations/for-you", { params: { diverse, topic } }), [diverse, topic]);
  const cold = list.data?.mode === "cold_start";
  return (<>
    <PageHead title="For you">{cold ? "A first selection from your subjects. Save or like a few papers and this list becomes personal."
      : "Ten papers chosen for you, from what you save, like and follow."}</PageHead>
    <div className="toolbar">
      {!cold && <label className="switch"><input type="checkbox" checked={diverse} onChange={(e) => setDiverse(e.target.checked)} />More variety</label>}
      <label>Topic<select value={topic} onChange={(e) => setTopic(e.target.value)}><option value="">All topics</option>
        {[...topics].sort((a, b) => a.name.localeCompare(b.name)).map((t) => <option key={t.topic} value={t.topic}>{t.name}</option>)}</select></label>
      <Link className="btn" to="/interests">Change my subjects</Link>
    </div>
    <Loaded from={list}>{(d) => <PaperList key={d.papers.map((p) => p.id).join()} papers={d.papers} ranked />}</Loaded>
  </>);
}
