import { BookOpen, ChevronDown, Heart, Link2, MessageSquareText, Sparkles, TrendingUp, Users } from "lucide-react";
import { useId, useState } from "react";
import { Link } from "react-router-dom";
import { useApp } from "./state";

const short = (t) => (t.length > 64 ? `${t.slice(0, 64).replace(/\s\S*$/, "")}…` : t);
const and = (list) => list.map((x, i) => <span key={i}>{i > 0 && (i === list.length - 1 ? " and " : ", ")}<b>{x}</b></span>);
const people = (n) => (n === 1 ? "1 reader" : `${n} readers`);

/** Says each fact the way a person would. main: the sentence of the card; tag: its short form; more: the full version. */
function word({ rule, data: d, papers }, verb) {
  const named = (d.titles ?? []).map((t, i) => <Link key={i} to={`/paper/${papers[i]}`}>{short(t)}</Link>);
  switch (rule) {
    case "reading_pattern": return { Icon: Heart, main: <>Because you {verb(papers[0])} {and(named.slice(0, 1))}</>, tag: "Fits what you read", more: <>People who enjoy {and(named)} often enjoy this one too.</> };
    case "close_meaning": return { Icon: BookOpen, main: <>Very close to {and(named)}, which you {verb(papers[0])}</>, tag: "Similar summary", more: <>Its summary says nearly the same kind of things as {and(named)}.</> };
    case "saved_together": return { Icon: Link2, main: <>Often read together with {and(named)}</>, tag: "Often read together", more: <>{people(d.count)} saved both this paper and {and(named)}.</> };
    case "similar_researchers": return { Icon: Users, main: <><b>{people(d.count)}</b> with your taste saved it</>, tag: `${people(d.count)} like you`, more: <>We looked at the 50 readers most like you: {d.count} of them saved it.</> };
    case "shared_terms": return { Icon: MessageSquareText, main: <>It's about {and(d.words.slice(0, 2))}, like your papers</>, tag: d.words.slice(0, 2).join(", "), more: <>Your papers and this one talk about {and(d.words)}.</> };
    case "about_you": return { Icon: MessageSquareText, main: <>It mentions {and(d.words.slice(0, 2))}, from your keywords</>, tag: "Your keywords", more: <>You asked for papers about {and(d.words)}.</> };
    case "chosen_topic": return { Icon: Sparkles, main: <>Because you follow <b>{d.topic}</b></>, tag: "A subject you follow", more: <>You follow <b>{d.topic}</b>.</> };
    case "popular": return { Icon: Users, main: <>A favourite in <b>{d.topic}</b></>, tag: `${people(d.count)} saved it`, more: <>{people(d.count)} saved it, which is a lot for this subject.</> };
    case "overview": return { Icon: BookOpen, main: <>A good first read in <b>{d.topic}</b></>, tag: "Introduction", more: <>It's an introduction or an overview, easier to start with.</> };
    case "newest": return { Icon: Sparkles, main: <>New in <b>{d.topic}</b></>, tag: "Recently added", more: <>It was added recently, and {people(d.count)} already saved it.</> };
    case "trend": return { Icon: TrendingUp, main: <><b>{d.topic}</b> is getting more and more readers</>, tag: "Trending subject", more: <><b>{d.topic}</b> is attracting more and more readers.</> };
    case "citation": return { Icon: Link2, main: <>Linked to {and(named)} by a citation</>, tag: "Linked by a citation", more: <>One of the two papers cites the other: this one and {and(named)}.</> };
    default: return { Icon: BookOpen, main: <>A paper on <b>{d.topic}</b></>, tag: d.count ? "A subject you read" : "New subject for you",
      more: d.count ? <>You already have {d.count === 1 ? "one paper" : `${d.count} papers`} on <b>{d.topic}</b>.</> : <><b>{d.topic}</b> is a new subject for you.</> };
  }
}

/** Which reason opens each card: the strongest one, unless the cards above already said the same thing twice. */
export function openings(papers) {
  const said = {};
  return papers.map(({ reasons = [] }) => {
    const about = (r) => `${r.data?.titles?.[0] ?? r.rule + (r.data?.topic ?? r.data?.words?.[0] ?? "")}`;
    const model = reasons.filter((r) => r.kind === "model");
    const pick = model.find((r) => (said[about(r)] ?? 0) < 2) ?? reasons[0];
    if (pick) said[about(pick)] = (said[about(pick)] ?? 0) + 1;
    return Math.max(0, reasons.indexOf(pick));
  });
}

/** One sentence, two small labels, and the rest on request. */
export default function Why({ reasons, first = 0 }) {
  const { lists } = useApp();
  const [open, setOpen] = useState(false);
  const id = useId();
  if (!reasons.length) return null;
  const verb = (p) => (lists.liked.has(p) ? "liked" : lists.saved.has(p) ? "saved" : lists.watchlist.has(p) ? "want to read" : "picked");
  const all = [reasons[first], ...reasons.filter((_, i) => i !== first)].map((r) => ({ ...word(r, verb), key: r.rule }));
  const { Icon, main } = all[0];
  return (
    <div className="why">
      <p className="why-main"><Icon size={17} aria-hidden /><span>{main}</span></p>
      {!open && all.length > 1 && <ul className="why-tags">{all.slice(1, 3).map((r) => <li key={r.key}><r.Icon size={13} aria-hidden />{r.tag}</li>)}</ul>}
      {open && <ul className="why-more" id={id}>{all.map((r) => <li key={r.key}><r.Icon size={15} aria-hidden /><span>{r.more}</span></li>)}</ul>}
      <button className="link why-button" aria-expanded={open} aria-controls={open ? id : undefined} onClick={() => setOpen(!open)}>{open ? "Close" : "Why this paper?"}<ChevronDown size={15} aria-hidden /></button>
    </div>);
}
