import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperList } from "../components";
import { useLoad } from "../state";

export default function Trending() {
  const t = useLoad(() => api("recommendations/trending"), []);
  return (<>
    <PageHead title="Trending">What readers are saving now, in your subjects and beyond.</PageHead>
    <Loaded from={t}>{(d) => {
      const yours = d.papers.filter((p) => p.yours), others = d.papers.filter((p) => !p.yours);
      return <>
        <section className="group"><h2>In your subjects</h2>
          {yours.length ? <><p>Recent papers that readers save most, in the subjects you read or follow.</p><PaperList papers={yours} cards /></>
            : <div className="notice"><p>Nothing recent here yet. Save a paper or <Link to="/interests">follow a subject</Link> to fill this part.</p></div>}</section>
        {others.length > 0 && <section className="group"><h2>Growing in other subjects</h2>
          <p>Subjects gaining readers fastest right now. They can be far from what you like.</p>
          <p className="tags">{d.topics.map((x) => <Link key={x.topic} className="chip" to={`/explore?topic=${x.topic}`}>{x.name}</Link>)}</p>
          <PaperList papers={others} cards /></section>}
        <p className="footnote">The papers have no publication date here. "Recent" means recently added to the collection.</p>
      </>;
    }}</Loaded>
  </>);
}
