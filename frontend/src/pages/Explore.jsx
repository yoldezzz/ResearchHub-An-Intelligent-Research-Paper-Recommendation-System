import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperList } from "../components";
import { useApp, useLoad } from "../state";

const SORTS = [["relevance", "Best match"], ["saves", "Most saved"], ["links", "Most connected"], ["newest", "Newest added"]];

export default function Explore() {
  const { topics } = useApp();
  const [url, setUrl] = useSearchParams();
  const get = (k) => url.get(k) ?? "";
  const [text, setText] = useState(get("q"));
  const [tag, setTag] = useState(get("tag"));
  const page = Number(get("page")) || 1;
  const change = (values) => setUrl((u) => {
    const n = new URLSearchParams(u);
    if (!("page" in values)) n.delete("page");
    for (const [k, v] of Object.entries(values)) v ? n.set(k, v) : n.delete(k);
    return n;
  });
  useEffect(() => { setText(get("q")); setTag(get("tag")); }, [url]);
  const found = useLoad(() => api("papers", { params: { ...Object.fromEntries(url), size: 20 } }), [url.toString()]);
  const fields = [...new Map(topics.map((t) => [t.field, t.field_name]))];
  const inField = topics.filter((t) => !get("field") || t.field === Number(get("field"))).sort((a, b) => a.name.localeCompare(b.name));
  return (<>
    <PageHead title="Explore">Search 16,980 papers by words, tag or topic. Author names are not part of this collection.</PageHead>
    <form className="search" role="search" onSubmit={(e) => { e.preventDefault(); change({ q: text.trim(), tag: tag.trim() }); }}>
      <input type="search" aria-label="Search papers" placeholder="Words in the title, abstract or tags" value={text} maxLength={200} onChange={(e) => setText(e.target.value)} />
      <input className="tag" aria-label="Tag" placeholder="Exact tag" value={tag} maxLength={60} onChange={(e) => setTag(e.target.value)} />
      <button className="btn primary">Search</button>
    </form>
    <div className="toolbar">
      <label>Field<select value={get("field")} onChange={(e) => change({ field: e.target.value, topic: "" })}><option value="">All fields</option>{fields.map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select></label>
      <label>Topic<select value={get("topic")} onChange={(e) => change({ topic: e.target.value })}><option value="">All topics</option>{inField.map((t) => <option key={t.topic} value={t.topic}>{t.name}</option>)}</select></label>
      <label>Sort by<select value={get("sort") || "relevance"} onChange={(e) => change({ sort: e.target.value })}>{SORTS.map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select></label>
      <label className="switch"><input type="checkbox" checked={get("in_title") === "true"} onChange={(e) => change({ in_title: e.target.checked ? "true" : "" })} />Titles only</label>
      <label className="switch"><input type="checkbox" checked={get("picks") === "true"} onChange={(e) => change({ picks: e.target.checked ? "true" : "" })} />Readers' picks only</label>
    </div>
    {get("picks") === "true" && <p className="hint">Papers that readers called a classic, a must-read or a favourite, or that several people here want to read. It's an opinion, so good papers can be missing.</p>}
    <Loaded from={found}>{(d) => d.total === 0 ? <div className="notice"><p>No paper matches all of this. Try fewer words, or remove a filter.</p>
      <button className="btn" onClick={() => setUrl({})}>Clear search</button></div> : <>
      <p className="count">{d.total.toLocaleString("en")} papers</p>
      <PaperList papers={d.papers} dismissable={false} />
      {d.total > 20 && <nav className="pager" aria-label="Pages"><button className="btn" disabled={page <= 1} onClick={() => change({ page: page - 1 })}>Previous</button>
        <span>Page {page} of {Math.ceil(d.total / 20).toLocaleString("en")}</span><button className="btn" disabled={page * 20 >= d.total} onClick={() => change({ page: page + 1 })}>Next</button></nav>}
    </>}</Loaded>
  </>);
}
