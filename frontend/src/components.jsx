import { Bookmark, BookmarkCheck, Clock, Heart, Network, Users, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "./api";
import { useApp } from "./state";

export function PageHead({ title, children }) {
  return <header className="page-head"><h1>{title}</h1>{children && <p>{children}</p>}</header>;
}

/** Shows loading, error or content, so every page handles the three cases the same way. */
export function Loaded({ from, children, rows = 4 }) {
  if (from.error) return (
    <div className="notice" role="alert"><p>{from.error.message}</p>
      {from.error.status !== 409 && <button className="btn" onClick={from.reload}>Try again</button>}</div>);
  if (!from.data) return <div aria-busy="true" aria-label="Loading">{Array.from({ length: rows }, (_, i) => <div key={i} className="skeleton" />)}</div>;
  return <div className={from.loading ? "refreshing" : ""}>{children(from.data)}</div>;
}

const sum = (parts, names) => names.reduce((t, n) => t + (parts[n] ?? 0), 0);
const one = (v) => (Math.abs(v) < 0.05 ? 0 : v).toFixed(1);   // avoids "-0.0"
export const split = (parts) => ({ people: sum(parts, ["als", "user_knn", "item_knn"]), text: sum(parts, ["tfidf", "minilm"]) });

export function Legend() {
  return <p className="legend"><span><i className="dot people" />People: what similar researchers saved</span>
    <span><i className="dot text" />Text: how close it is to their own papers</span></p>;
}

function Evidence({ parts, max }) {
  const { people, text } = split(parts);
  const width = (v) => `${(100 * Math.max(0, v)) / max}%`;
  return (
    <div className="evidence" role="img" aria-label={`Score ${one(people + text)}: people ${one(people)}, text ${one(text)}`}>
      <div className="evidence-track"><i className="people" style={{ width: width(people) }} /><i className="text" style={{ width: width(text) }} /></div>
      <span>People {one(people)}, text {one(text)}</span>
    </div>);
}

/** Save, like and watchlist. All three tell the recommender what the person enjoys. */
export function PaperActions({ paper, words }) {
  const { profile, lists, toggle } = useApp();
  if (profile.is_admin) return null;      // the administrator has no reading list
  const kinds = [["saved", lists.saved.has(paper.id) ? BookmarkCheck : Bookmark, lists.saved.has(paper.id) ? "Saved" : "Save"],
    ["liked", Heart, lists.liked.has(paper.id) ? "Liked" : "Like"], ["watchlist", Clock, lists.watchlist.has(paper.id) ? "On watchlist" : "Watchlist"]];
  return kinds.map(([kind, Icon, word]) => {
    const on = lists[kind].has(paper.id), text = words || kind === "saved";
    return <button key={kind} className={`btn ${on ? "on" : ""} ${text ? "" : "icon"}`} aria-pressed={on} title={text ? undefined : word}
      aria-label={text ? undefined : `${word}: ${paper.title}`} onClick={() => toggle(kind, paper)}>
      <Icon size={16} aria-hidden fill={on && kind === "liked" ? "currentColor" : "none"} />{text && word}</button>;
  });
}

export function Meta({ paper }) {
  return <p className="meta"><Link className="topic" to={`/explore?topic=${paper.topic_id}`}>{paper.topic}</Link>
    <span title="Researchers who saved it"><Users size={14} aria-hidden /> {paper.saves} saved it</span>
    {paper.citation_links > 0 && <span title="Citation links inside this collection"><Network size={14} aria-hidden /> {paper.citation_links} {paper.citation_links === 1 ? "link" : "links"}</span>}</p>;
}

export function PaperCard({ paper, rank, max, onDismiss, children }) {
  const [open, setOpen] = useState(false);
  const reasons = paper.reasons ?? [];
  const shown = open ? reasons : reasons.slice(0, 2);
  return (
    <article className="paper">
      {rank && <span className="rank" aria-label={`Rank ${rank}`}>{rank}</span>}
      <div className="paper-body">
        <h3><Link to={`/paper/${paper.id}`}>{paper.title}</Link></h3>
        <Meta paper={paper} />
        {paper.snippet && <p className="snippet">{paper.snippet}…</p>}
        {max > 0 && paper.parts && <Evidence parts={paper.parts} max={max} />}
        {reasons.length > 0 && <ul className="reasons">{shown.map((r) => <li key={r.rule} className={r.kind}>{r.text}</li>)}</ul>}
        {reasons.length > 2 && <button className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Show fewer reasons" : `Show ${reasons.length - 2} more reason${reasons.length > 3 ? "s" : ""}`}</button>}
        {children}
      </div>
      <div className="paper-actions"><PaperActions paper={paper} />
        {onDismiss && <button className="btn icon" onClick={onDismiss} aria-label={`Not interested in ${paper.title}`} title="Not interested"><X size={16} /></button>}</div>
    </article>);
}

export function PaperList({ papers, ranked, dismissable = true }) {
  const { dismiss } = useApp();
  const [gone, setGone] = useState([]);
  const max = Math.max(0, ...papers.filter((p) => p.parts).map((p) => { const s = split(p.parts); return Math.max(0, s.people) + Math.max(0, s.text); }));
  const left = papers.filter((p) => !gone.includes(p.id));
  if (!left.length) return <div className="notice"><p>No papers left in this list. Reload the page for new suggestions, or show more topics.</p></div>;
  return <div className="papers">{left.map((p) => (
    <PaperCard key={p.id} paper={p} rank={ranked && papers.indexOf(p) + 1} max={max} onDismiss={dismissable && (() => {
      setGone((g) => [...g, p.id]);
      dismiss(p, () => setGone((g) => g.filter((id) => id !== p.id)));
    })} />))}</div>;
}

/** The background text, with topics proposed from it. */
export function Background({ value, onChange, chosen, onPick }) {
  const { topics } = useApp();
  const [found, setFound] = useState([]);
  useEffect(() => {
    if (value.trim().length < 4) return setFound([]);
    let live = true;
    const wait = setTimeout(() => api("topics/suggested", { params: { text: value } }).then((r) => live && setFound(r), () => {}), 500);
    return () => { live = false; clearTimeout(wait); };
  }, [value]);
  const fresh = topics.filter((t) => found.includes(t.topic) && !chosen.includes(t.topic));
  return <div className="background">
    <textarea aria-label="Your background" rows={3} maxLength={500} value={value} onChange={(e) => onChange(e.target.value)}
      placeholder="For example: business analytics student, writing a thesis on customer reviews and text mining" />
    {fresh.length > 0 && <p className="tags"><span>Suggested topics:</span>{fresh.map((t) =>
      <button type="button" key={t.topic} className="chip" aria-label={`Add ${t.name}`} onClick={() => onPick(t.topic)}>+ {t.name}</button>)}</p>}
  </div>;
}

export function TopicPicker({ chosen, onToggle, disabled = [] }) {
  const { topics } = useApp();
  const fields = useMemo(() => Object.entries(Object.groupBy(topics, (t) => t.field_name)), [topics]);
  return <div className="topic-picker">{fields.map(([field, list]) => (
    <fieldset key={field}><legend>{field}</legend>{list.map((t) => (
      <button type="button" key={t.topic} className="chip" aria-pressed={chosen.includes(t.topic)} disabled={disabled.includes(t.topic)}
        title={t.words.slice(0, 6).join(", ")} onClick={() => onToggle(t.topic)}>{t.name}</button>))}</fieldset>))}</div>;
}

/** Horizontal bars with the value written at the end: readable without colour or hover. */
export function Bars({ rows, format = (v) => v.toFixed(3), highlight }) {
  const max = Math.max(...rows.map((r) => r.value));
  return <div className="bars">{rows.map((r) => (
    <div className="bar-row" key={r.label} title={`${r.label}: ${format(r.value)}`}><span className="bar-label">{r.label}</span>
      <span className="bar-track"><i className={!highlight || highlight === r.key ? "" : "muted"} style={{ width: `${(82 * r.value) / max}%` }} /><b>{format(r.value)}</b></span></div>))}</div>;
}

export function Spark({ values, forecast, label }) {
  const [at, setAt] = useState(null);
  const W = 260, H = 64, all = [...values, forecast], max = Math.max(...all) * 1.12;
  const x = (i) => 6 + (i * (W - 12)) / (all.length - 1), y = (v) => H - 4 - (v * (H - 10)) / max;
  const i = at ?? all.length - 1;
  return (
    <figure className="spark">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${label}: from ${values[0]}% to ${values.at(-1)}%, forecast ${forecast}%`}
        onPointerMove={(e) => { const b = e.currentTarget.getBoundingClientRect(); setAt(Math.max(0, Math.min(all.length - 1, Math.round(((e.clientX - b.left) / b.width * W - 6) / (W - 12) * (all.length - 1))))); }}
        onPointerLeave={() => setAt(null)}>
        <line x1="0" x2={W} y1={H - 4} y2={H - 4} className="axis" />
        <polyline points={values.map((v, k) => `${x(k)},${y(v)}`).join(" ")} />
        {at != null && <line x1={x(i)} x2={x(i)} y1="0" y2={H - 4} className="axis" />}
        <circle cx={x(i)} cy={y(all[i])} r="4.5" className={i === values.length ? "forecast" : ""} />
      </svg>
      <figcaption>{i === values.length ? `Forecast, next slice: ${forecast}%` : `Slice ${i + 1} of ${values.length}: ${all[i]}%`}</figcaption>
    </figure>);
}
