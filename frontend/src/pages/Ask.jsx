import { MessageCircleQuestion } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperList } from "../components";
import { useLoad } from "../state";

const EXAMPLES = ["What are the main methods for detecting communities in networks?", "Why do people tag web resources?", "How do microRNAs find their targets?"];

/** The numbers in the answer open the paper they stand for. */
function Cited({ text, papers }) {
  return text.split(/(\[\d+\])/).map((part, i) => {
    const paper = papers[Number(part.match(/^\[(\d+)\]$/)?.[1]) - 1];
    return paper ? <Link key={i} className="cite" to={`/paper/${paper.id}`} title={paper.title} aria-label={`Source ${part.slice(1, -1)}: ${paper.title}`}>{part.slice(1, -1)}</Link> : part;
  });
}

function Reply({ answer }) {
  const { mode, text, passages, papers } = answer;
  if (!papers.length) return <div className="notice"><p>Nothing in this collection seems to be about that. Try other words, or a question about a research subject.</p></div>;
  return <>
    <section className="answer" aria-label="Answer">
      {mode === "written" && <><p><Cited text={text} papers={papers} /></p>
        <small>Written by an AI from the abstracts below. It can make mistakes, so check the papers.</small></>}
      {mode === "passages" && <><h2>What the papers say</h2>
        {passages.map((p) => <blockquote key={p.paper}>{p.text} <Cited text={`[${p.paper}]`} papers={papers} /></blockquote>)}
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
  const service = useLoad(() => api("ask"), []);
  const answer = useLoad(() => (asked ? api("ask", { method: "POST", body: { question: asked } }) : Promise.resolve(null)), [asked]);
  const ask = (question) => { setText(question); question === asked ? answer.reload() : setAsked(question); };
  const ready = text.trim().length >= 3 && !(asked && answer.loading);
  return (<>
    <PageHead title="Ask">Ask a question in your own words. The answer comes only from the papers in this collection.</PageHead>
    <form className="search" onSubmit={(e) => { e.preventDefault(); if (ready) ask(text.trim()); }}>
      <input aria-label="Your question" placeholder="What would you like to know?" value={text} maxLength={300} onChange={(e) => setText(e.target.value)} />
      <button className="btn primary" disabled={!ready}><MessageCircleQuestion size={17} aria-hidden />Ask</button>
    </form>
    {service.data?.external && <p className="hint">Your question is sent to {service.data.external} to write the answer. Your name and your lists are not. Please don't include personal details.</p>}
    {!asked && <div className="filters">{EXAMPLES.map((q) => <button key={q} className="chip" onClick={() => ask(q)}>{q}</button>)}</div>}
    <div aria-live="polite">{asked && (answer.loading ? <div aria-busy="true"><p className="count">Reading the papers…</p><div className="skeleton" /></div>
      : <Loaded from={answer}>{(d) => <Reply key={asked} answer={d} />}</Loaded>)}</div>
  </>);
}
