import { api } from "../api";
import { Legend, Loaded, PageHead, PaperList, Spark } from "../components";
import { useLoad } from "../state";

export default function Trending() {
  const t = useLoad(() => api("recommendations/trending"), []);
  return (<>
    <PageHead title="Trending">Topics taking a growing share of the papers added to CiteULike, and recent papers from them.</PageHead>
    <Loaded from={t}>{(d) => <>
      <div className="trend-grid">{d.topics.map((x) => (
        <section key={x.topic}><h3>{x.name}</h3><p><b>{x["before_%"]}% to {x["recent_%"]}%</b> of papers added</p>
          <Spark values={x["series_%"]} forecast={x["forecast_%"]} label={x.name} /></section>))}</div>
      <p className="footnote">The dataset has no dates. Papers are cut into 40 equal slices in the order they were added, so this shows interest among CiteULike users, not how much was published.</p>
      <section className="group"><h2>Recent papers in these topics, best matches first</h2>
        {d.papers.length ? <><Legend /><PaperList papers={d.papers} /></> : <div className="notice"><p>You hide all the growing topics. Unhide some in Interests to see their papers.</p></div>}</section>
    </>}</Loaded>
  </>);
}
