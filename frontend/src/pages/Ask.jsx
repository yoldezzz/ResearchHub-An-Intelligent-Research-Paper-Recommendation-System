import { ArrowDownRight, ArrowRight, ArrowUpRight, MessageCircleQuestion } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperList } from "../components";
import { useLoad } from "../state";

const EXAMPLES = ["Which topics are trending?", "What are the main methods for detecting communities in networks?", "Why do people tag web resources?", "How do microRNAs find their targets?"];

/** The numbers in the answer open the paper they stand for. */
function Cited({ text, papers }) {
  return text.split(/(\[\d+\])/).map((part, i) => {
    const paper = papers[Number(part.match(/^\[(\d+)\]$/)?.[1]) - 1];
    return paper ? <Link key={i} className="cite" to={`/paper/${paper.id}`} title={paper.title} aria-label={`Source ${part.slice(1, -1)}: ${paper.title}`}>{part.slice(1, -1)}</Link> : part;
  });
}

const CHANGES = { rising: [ArrowUpRight, "Growing"], falling: [ArrowDownRight, "Shrinking"], steady: [ArrowRight, "No clear change"] };

function TrendReply({ answer, onPapers }) {
  const { trends, papers, closest, general } = answer;
  const title = general ? `Subjects ${trends[0].change === "falling" ? "shrinking" : "growing"} fastest here` : closest ? "The closest subject here" : trends.length === 1 ? "Is this subject growing?" : "How these subjects are changing";
  return <>
    <section className="answer" aria-label="Answer"><h2>{title}</h2>
      <ul className="trend-list">{trends.map((t) => { const [Icon, word] = CHANGES[t.change]; return (
        <li key={t.topic} className={t.change}><Icon size={20} aria-hidden /><div><Link to={`/explore?topic=${t.topic}`}>{t.name}</Link><b>{word}</b>
          {t.before != null && <span>{t.before.toFixed(1)}% → {t.recent.toFixed(1)}% of new papers</span>}</div></li>); })}</ul>
      <small>Measured from the order in which papers joined this collection. It is an older collection, so this is not today's research news.</small></section>
    <p className="hint">Looking for what the papers say instead? <button className="link" onClick={onPapers}>Search the papers</button></p>
    {papers.length > 0 && <><h2 className="sources">Popular new papers in {trends.length === 1 ? "this subject" : "these subjects"}</h2><PaperList papers={papers} dismissable={false} /></>}
  </>;
}

function Reply({ answer, onPapers }) {
  const { mode, lead, points, passages, papers } = answer;
  if (mode === "trends") return <TrendReply answer={answer} onPapers={onPapers} />;
  if (!papers.length) return <div className="notice"><p>Nothing in this collection seems to be about that. Try other words, or a question about a research subject.</p></div>;
  return <>
    <section className="answer" aria-label="Answer">
      {mode === "written" && <>{lead && <p><Cited text={lead} papers={papers} /></p>}
        {points.length > 0 && <ul className="points">{points.map((p, i) => <li key={i}>{p.name && <b>{p.name}</b>}<span><Cited text={p.text} papers={papers} /></span></li>)}</ul>}
        <small>Written by an AI from the abstracts below. It can make mistakes, so check the papers.</small></>}
      {mode === "passages" && <><h2>What the papers say</h2>
        <ul className="points">{passages.map((p) => <li key={p.paper}><span>{p.text} <Cited text={`[${p.paper}]`} papers={papers} /></span></li>)}</ul>
        <small>Sentences copied from the abstracts that are closest to your question.</small></>}
      {mode === "not_found" && <p>These papers don't answer your question, but they are the closest ones here.</p>}
    </section>
    <h2 className="sources">{mode === "not_found" ? "Closest papers" : "Papers used"}</h2>
    <PaperList papers={papers} ranked dismissable={false} />
  </>;
}

export default function Ask() {
  const [text, setText] = useState("");
  const [asked, setAsked] = useState("");
  const [papersOnly, setPapersOnly] = useState(false);
  const service = useLoad(() => api("ask"), []);
  const answer = useLoad(() => (asked ? api("ask", { method: "POST", body: { question: asked, papers_only: papersOnly } }) : Promise.resolve(null)), [asked, papersOnly]);
  const ask = (question) => { setText(question); setPapersOnly(false); question === asked && !papersOnly ? answer.reload() : setAsked(question); };
  const ready = text.trim().length >= 3 && !(asked && answer.loading);
  return (<>
    <PageHead title="Ask">Ask a question in your own words. Answers come from the papers and the trends of this collection.</PageHead>
    <form className="search" onSubmit={(e) => { e.preventDefault(); if (ready) ask(text.trim()); }}>
      <input aria-label="Your question" placeholder="What would you like to know?" value={text} maxLength={300} onChange={(e) => setText(e.target.value)} />
      <button className="btn primary" disabled={!ready}><MessageCircleQuestion size={17} aria-hidden />Ask</button>
    </form>
    {service.data?.external && <p className="hint">Your question is sent to {service.data.external} to write the answer. Your name and your lists are not. Please don't include personal details.</p>}
    {!asked && <div className="filters">{EXAMPLES.map((q) => <button key={q} className="chip" onClick={() => ask(q)}>{q}</button>)}</div>}
    <div aria-live="polite">{asked && (answer.loading ? <div aria-busy="true"><p className="count">Reading the papers…</p><div className="skeleton" /></div>
      : <Loaded from={answer}>{(d) => <Reply key={asked} answer={d} onPapers={() => setPapersOnly(true)} />}</Loaded>)}</div>
  </>);
}
