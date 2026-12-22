import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperCard } from "../components";
import { useApp, useLoad } from "../state";

const TABS = [["saved", "Saved", "You haven't saved any paper yet."], ["liked", "Liked", "Papers you like will appear here."],
  ["watchlist", "Watchlist", "Papers you want to read later will appear here."]];

export default function Library() {
  const { lists, setToast } = useApp();
  const [tab, setTab] = useState("saved");
  const lib = useLoad(() => api("library"), []);
  const setRead = async (p, is_read) => {
    try { await api(`library/${p.id}`, { method: "PUT", body: { is_read } }); lib.reload(); } catch (e) { setToast({ text: e.message }); }
  };
  return (<>
    <PageHead title="Library">Your papers. All three lists help us choose what to suggest next.</PageHead>
    <div className="toolbar"><div className="segmented" role="group" aria-label="List">{TABS.map(([k, name]) =>
      <button key={k} aria-pressed={tab === k} onClick={() => { setTab(k); lib.reload(); }}>{name} ({lists[k].size})</button>)}</div></div>
    <Loaded from={lib}>{(all) => {
      const rows = all.filter((p) => lists[tab].has(p.id));
      return rows.length === 0 ? <div className="notice"><p>{TABS.find(([k]) => k === tab)[2]}</p><Link className="btn primary" to="/explore">Explore papers</Link></div>
        : <div className="papers">{rows.map((p) => <PaperCard key={p.id} paper={p}>
          {tab === "saved" && <label className="switch"><input type="checkbox" checked={p.is_read} onChange={(e) => setRead(p, e.target.checked)} />Read</label>}</PaperCard>)}</div>;
    }}</Loaded>
  </>);
}
