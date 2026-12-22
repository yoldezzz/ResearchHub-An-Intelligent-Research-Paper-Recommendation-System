import { Award, Bookmark, BookmarkCheck, Check, Clock, Heart, Network, Users, X } from "lucide-react";
import { useMemo, useState } from "react";
import { flushSync } from "react-dom";
import { Link } from "react-router-dom";
import { look, ROLES } from "./looks";
import { useApp } from "./state";
import Why, { openings } from "./Why";

/** Lets the browser animate a change of the page, where it can. */
export function smooth(change) {
  if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return change();
  document.startViewTransition(() => flushSync(change));
}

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

const PICKS = { classic: ["a classic", "A reader tagged it as a classic"], must_read: ["a must-read", "A reader tagged it as important or a must-read"],
  liked: ["a favourite", "A reader tagged it as interesting or a favourite"], members: ["wanted now", "Several people here liked it or want to read it"] };

export function Meta({ paper }) {
  const { profile } = useApp();
  return <p className="meta"><Link className="topic" to={`/explore?topic=${paper.topic_id}`}>{paper.topic}</Link>
    <span title="Researchers who saved it"><Users size={14} aria-hidden /> {paper.saves} saved it</span>
    {paper.pick && <span className="pick" title={PICKS[paper.pick][1]}><Award size={14} aria-hidden /> Readers' pick: {PICKS[paper.pick][0]}</span>}
    {profile.is_admin && paper.citation_links > 0 && <span title="Citation links inside this collection"><Network size={14} aria-hidden /> {paper.citation_links} {paper.citation_links === 1 ? "link" : "links"}</span>}</p>;
}

/** The rules as the engine states them, for the administrator. */
function Technical({ reasons }) {
  const [open, setOpen] = useState(false);
  return <>{reasons.length > 0 && <ul className="reasons">{(open ? reasons : reasons.slice(0, 2)).map((r) => <li key={r.rule} className={r.kind}>{r.text}</li>)}</ul>}
    {reasons.length > 2 && <button className="link" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Show fewer reasons" : `Show ${reasons.length - 2} more reason${reasons.length > 3 ? "s" : ""}`}</button>}</>;
}

export function PaperCard({ paper, first, rank, max, onDismiss, children }) {
  const { profile } = useApp();
  const reasons = paper.reasons ?? [];
  return (
    <article className="paper" style={{ ...look(paper.field).style, viewTransitionName: `paper-${paper.id}` }}>
      <div className="paper-side"><FieldTile field={paper.field} size={20} />{rank && <span className="rank" aria-label={`Rank ${rank}`}>{rank}</span>}</div>
      <div className="paper-body">
        <h3><Link to={`/paper/${paper.id}`}>{paper.title}</Link></h3>
        <Meta paper={paper} />
        {paper.snippet && <p className="snippet">{paper.snippet}…</p>}
        {max > 0 && paper.parts && <Evidence parts={paper.parts} max={max} />}
        {profile.is_admin ? <Technical reasons={reasons} /> : <Why reasons={reasons} first={first} />}
        {children}
      </div>
      <div className="paper-actions"><PaperActions paper={paper} />
        {onDismiss && <button className="btn icon" onClick={onDismiss} aria-label={`Not for me: ${paper.title}`} title="Not for me: show fewer like this"><X size={16} /></button>}</div>
    </article>);
}

export function PaperList({ papers, ranked, dismissable = true, cards }) {
  const { dismiss } = useApp();
  const [gone, setGone] = useState([]);
  const max = Math.max(0, ...papers.filter((p) => p.parts).map((p) => { const s = split(p.parts); return Math.max(0, s.people) + Math.max(0, s.text); }));
  const left = papers.filter((p) => !gone.includes(p.id));
  const first = openings(papers);
  if (!left.length) return <div className="notice"><p>No papers left in this list. Reload the page for new suggestions, or show more topics.</p></div>;
  return <div className={`papers ${cards ? "cards" : ""}`}>{left.map((p) => (
    <PaperCard key={p.id} paper={p} first={first[papers.indexOf(p)]} rank={ranked && papers.indexOf(p) + 1} max={max} onDismiss={dismissable && (() => {
      smooth(() => setGone((g) => [...g, p.id]));
      dismiss(p, () => setGone((g) => g.filter((id) => id !== p.id)));
    })} />))}</div>;
}

/** Clickable cards for the occupation. */
export function RolePicker({ value, onPick }) {
  return <div className="choices roles" role="radiogroup" aria-label="What do you do?">{ROLES.map(([key, name, hint, Icon, hue]) => (
    <button type="button" key={key} role="radio" aria-checked={value === key} className="choice" style={{ "--h": hue }} onClick={() => onPick(value === key ? "" : key)}>
      <span className="tile"><Icon size={22} aria-hidden /></span><b>{name}</b><small>{hint}</small></button>))}</div>;
}

export const FieldTile = ({ field, size = 18 }) => { const { Icon, style } = look(field); return <span className="tile" style={style} title={field}><Icon size={size} aria-hidden /></span>; };

/** fields: show only the topics of these fields (all if left out). */
export function TopicPicker({ chosen, onToggle, disabled = [], fields }) {
  const { topics } = useApp();
  const groups = useMemo(() => Object.entries(Object.groupBy(topics, (t) => t.field_name)), [topics]);
  return <div className="topic-picker">{groups.filter(([f]) => !fields || fields.includes(f)).map(([field, list]) => (
    <fieldset key={field} style={look(field).style}><legend><FieldTile field={field} size={15} />{field}</legend>{list.map((t) => (
      <button type="button" key={t.topic} className="chip" aria-pressed={chosen.includes(t.topic)} disabled={disabled.includes(t.topic)}
        title={t.words.slice(0, 6).join(", ")} onClick={() => onToggle(t.topic)}>{chosen.includes(t.topic) && <Check size={13} aria-hidden />}{t.name}</button>))}</fieldset>))}</div>;
}

/** Horizontal bars with the value written at the end: readable without colour or hover. */
export function Bars({ rows, format = (v) => v.toFixed(3), highlight }) {
  const max = Math.max(...rows.map((r) => r.value));
  const room = Math.max(...rows.map((r) => format(r.value).length)) * 0.6 + 1;   // rem kept for the numbers, so that no bar is squeezed
  return <div className="bars">{rows.map((r) => (
    <div className="bar-row" key={r.label} title={`${r.label}: ${format(r.value)}`}><span className="bar-label">{r.label}</span>
      <span className="bar-track"><i className={!highlight || highlight === r.key ? "" : "muted"} style={{ width: `calc((100% - ${room}rem) * ${r.value / max})` }} /><b>{format(r.value)}</b></span></div>))}</div>;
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
