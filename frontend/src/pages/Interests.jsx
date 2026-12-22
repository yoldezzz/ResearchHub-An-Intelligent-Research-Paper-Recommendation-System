import { X } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Background, Bars, Loaded, PageHead, PaperList, TopicPicker } from "../components";
import { useApp, useLoad } from "../state";

export default function Interests() {
  const { profile, refresh, setToast } = useApp();
  const [mine, setMine] = useState(profile.interests);
  const [mode, setMode] = useState("topics");
  const [word, setWord] = useState("");
  const [about, setAbout] = useState(profile.interests.background);
  const [version, setVersion] = useState(0);
  const list = useLoad(() => api("recommendations/interests"), [version]);
  useEffect(() => { refresh().catch(() => {}); }, []);   // papers may have been saved since the last visit

  const store = async (next) => {
    const before = mine;
    setMine(next);
    try { await api("interests", { method: "PUT", body: next }); await refresh(); setVersion((v) => v + 1); }
    catch (e) { setMine(before); setToast({ text: e.message }); }
  };
  const toggle = (id) => store({ ...mine, [mode]: mine[mode].includes(id) ? mine[mode].filter((t) => t !== id) : [...mine[mode], id] });
  const addWord = (e) => {
    e.preventDefault();
    const w = word.trim().toLowerCase();
    if (w.length > 1 && !mine.keywords.includes(w)) store({ ...mine, keywords: [...mine.keywords, w] });
    setWord("");
  };
  const detected = profile.detected;
  return (<>
    <PageHead title="Interests">What we learned from your papers, and what you want more or less of.</PageHead>
    {detected ? <section className="group"><h2>Learned from your {detected.papers} papers</h2>
      <Bars rows={detected.topics.map((t) => ({ key: t.topic, label: t.name, value: t.papers }))} format={(v) => String(v)} />
      <p className="keywords">Frequent terms: {detected.keywords.join(", ")}</p></section>
      : <div className="notice"><p>We haven't learned from your reading yet. Save or like a few papers and your interests will appear here.</p><Link className="btn primary" to="/">Go to For you</Link></div>}
    <section className="group"><h2>Your background</h2><p>Your studies, your job or your current project. Papers that match it are favoured.</p>
      <Background value={about} onChange={setAbout} chosen={[...mine.topics, ...mine.hidden_topics]} onPick={(id) => store({ ...mine, topics: [...mine.topics, id] })} />
      <button className="btn" disabled={about.trim() === mine.background} onClick={() => store({ ...mine, background: about.trim() })}>Save background</button></section>
    <section className="group"><h2>Your keywords</h2>
      <form className="search" onSubmit={addWord}><input aria-label="New keyword" placeholder="For example: causal inference" maxLength={60} value={word} onChange={(e) => setWord(e.target.value)} /><button className="btn">Add keyword</button></form>
      <p className="tags">{mine.keywords.map((k) => <button key={k} className="chip" aria-label={`Remove ${k}`} onClick={() => store({ ...mine, keywords: mine.keywords.filter((w) => w !== k) })}>{k} <X size={13} aria-hidden /></button>)}</p></section>
    <section className="group"><h2>Your topics</h2>
      <div className="segmented" role="group" aria-label="Topic action">{[["topics", `Follow (${mine.topics.length})`], ["hidden_topics", `Hide (${mine.hidden_topics.length})`]].map(([k, l]) =>
        <button key={k} aria-pressed={mode === k} onClick={() => setMode(k)}>{l}</button>)}</div>
      <p>{mode === "topics" ? "Followed topics get more place in your suggestions." : "Hidden topics never appear in your recommendations."}</p>
      <TopicPicker chosen={mine[mode]} disabled={mine[mode === "topics" ? "hidden_topics" : "topics"]} onToggle={toggle} /></section>
    <section className="group"><h2>Papers that match your interests</h2><p>Chosen from their content only, not from what other people read.</p>
      <Loaded from={list}>{(d) => <PaperList key={version} papers={d.papers} />}</Loaded></section>
  </>);
}
