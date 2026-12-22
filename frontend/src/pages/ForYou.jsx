import { Layers, RefreshCw, Shuffle, SlidersHorizontal } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PaperList, smooth } from "../components";
import Deck from "../Deck";
import { look } from "../looks";
import { useApp, useLoad } from "../state";

export default function ForYou() {
  const { profile, topics, lists, refused, refresh } = useApp();
  const [diverse, setDiverse] = useState(false);
  const [topic, setTopic] = useState("");
  const [sorting, setSorting] = useState(false);
  const wanted = JSON.stringify(profile.interests);      // a change in Profile, even one still being saved, reloads the list
  const list = useLoad(() => api("recommendations/for-you", { params: { diverse, topic } }), [diverse, topic, wanted]);
  const cold = list.data?.mode === "cold_start";
  // the list is out of date as soon as the reader saves, likes, refuses or removes something
  const now = Object.values(lists).map((s) => [...s].sort().join()).join("|") + "|" + refused.join();
  const [used, setUsed] = useState(now);
  const stale = list.data && now !== used;
  useEffect(() => { if (list.data) setUsed(now); }, [list.data]);
  const update = () => { list.reload(); refresh().catch(() => {}); scrollTo({ top: 0, behavior: "smooth" }); };

  const mine = [...new Set([...profile.interests.topics, ...(profile.detected?.topics ?? []).map((t) => t.topic)])]
    .slice(0, 7).map((id) => topics.find((t) => t.topic === id)).filter(Boolean);
  return (<>
    <header className="page-head hero-head"><div><h1>{cold ? `Welcome, ${profile.display_name}` : `Picked for you, ${profile.display_name}`}</h1>
      <p>{cold ? "A first selection from your subjects. Like a few papers and it becomes personal." : "Chosen from what you save, like and follow."}</p></div>
      <button className="btn primary" aria-pressed={sorting} onClick={() => smooth(() => setSorting(!sorting))}><Layers size={17} aria-hidden />{sorting ? "Back to the list" : "Sort papers quickly"}</button></header>
    <div className="filters" role="group" aria-label="Filter by subject">
      <button className="chip" aria-pressed={topic === ""} onClick={() => setTopic("")}>All</button>
      {mine.map((t) => <button key={t.topic} className="chip tinted" style={look(t.field_name).style} aria-pressed={topic === t.topic} onClick={() => setTopic(topic === t.topic ? "" : t.topic)}>{t.name}</button>)}
      <Link className="chip" to="/interests"><SlidersHorizontal size={14} aria-hidden />Edit</Link>
      {!cold && <button className="chip push" aria-pressed={diverse} onClick={() => setDiverse(!diverse)}><Shuffle size={14} aria-hidden />More variety</button>}
    </div>
    <Loaded from={list}>{(d) => { const key = d.papers.map((p) => p.id).join(); return sorting
      ? <Deck key={key} papers={d.papers}><h2>All sorted</h2><p>Your answers are already counted.</p><button className="btn primary" onClick={update}>Show me ten more</button></Deck>
      : <PaperList key={key} papers={d.papers} ranked cards />; }}</Loaded>
    {stale && !sorting && <button className="btn primary refresh" onClick={update}><RefreshCw size={16} aria-hidden />Update my suggestions</button>}
  </>);
}
