import { api } from "../api";
import { Bars, Loaded, PageHead } from "../components";
import { useLoad } from "../state";

const num = (n) => n.toLocaleString("en");
const CLEANING = [["Paper numbers start at 1 in one file and at 0 in the others", "Converted to 0", "Each abstract stays with its own paper"],
  ["Damaged characters and LaTeX or HTML remains", "Repaired or removed", "Names and words stay searchable"],
  ["Abstracts that are not fully English", "Kept and flagged", "They have real bookmarks"],
  ["Duplicate records of the same work", "Kept and linked", "A paper already read is never suggested under another number"],
  ["Tags such as network and networks, or used on fewer than 5 papers", "Merged or removed", "Rare tags cannot connect papers"],
  ["Tags about reading status, such as to_read", "Removed", "They do not describe a topic"]];

export default function Dataset() {
  const data = useLoad(() => api("admin/dashboard"), []);
  return (<>
    <PageHead title="Dataset">CiteULike-a: who bookmarked which scientific papers. Explored and cleaned before any model was trained.</PageHead>
    <Loaded from={data}>{({ dataset: d }) => { const p = d.preprocessing, total = p.train + p.val + p.test; return <>
      <dl className="tiles"><div><dt>Researchers</dt><dd>{num(d.users)}</dd></div><div><dt>Papers</dt><dd>{num(d.papers)}</dd></div><div><dt>Bookmarks</dt><dd>{num(d.bookmarks)}</dd></div>
        <div><dt>Of the user and paper table is empty</dt><dd>{(100 * d.sparsity).toFixed(1)}%</dd></div></dl>
      <div className="columns group"><section><h2>Researchers by number of bookmarks</h2><Bars rows={d.researchers_by_bookmarks.map((r) => ({ label: r.range, value: r.count }))} format={num} /><p className="footnote">Half have {d.bookmarks_per_user.median} or fewer. The most active has {d.bookmarks_per_user.max}.</p></section>
        <section><h2>Papers by number of bookmarks</h2><Bars rows={d.papers_by_bookmarks.map((r) => ({ label: r.range, value: r.count }))} format={num} /><p className="footnote">The most saved 20% of papers receive {(100 * d.top20pct_papers_share_of_bookmarks).toFixed(0)}% of all bookmarks.</p></section></div>
      <div className="columns group"><section><h2>Most frequent tags</h2><Bars rows={d.top_tags.map((r) => ({ label: r.name, value: r.papers }))} format={num} /></section>
        <section><h2>Most frequent words in abstracts</h2><Bars rows={d.top_keywords.map((r) => ({ label: r.name, value: r.papers }))} format={num} /></section></div>
      <section className="group"><h2>Problems found and decisions</h2><p>{p.non_english_abstracts} abstracts not fully English, {p.duplicate_records_linked} duplicate records, {num(p.papers_without_kept_tag)} papers without a usable tag, {num(d.papers_without_citation_link)} without a citation link. No title or abstract is missing.</p>
        <div className="scroll"><table className="words"><thead><tr><th>Problem</th><th>Decision</th><th>Reason</th></tr></thead><tbody>{CLEANING.map((r) => <tr key={r[0]}>{r.map((c) => <td key={c}>{c}</td>)}</tr>)}</tbody></table></div></section>
      <section className="group"><h2>Training and test</h2><p>Each researcher's bookmarks are split at random. The dataset has no dates, so a split by time is impossible. The test part is never used for training or tuning.</p>
        <Bars rows={[["Training", p.train], ["Validation (tuning)", p.val], ["Test (final results)", p.test]].map(([label, value]) => ({ label, value }))} format={(v) => `${num(v)} (${Math.round((100 * v) / total)}%)`} /></section>
      <section className="group"><h2>Most saved papers</h2><Bars rows={d.most_bookmarked.slice(0, 6).map((x) => ({ label: x.title, value: x.bookmarks }))} format={String} /></section>
      <p className="footnote">Not in the dataset: authors, publication dates, journals or conferences, and the time of each bookmark.</p></>; }}</Loaded>
  </>);
}
