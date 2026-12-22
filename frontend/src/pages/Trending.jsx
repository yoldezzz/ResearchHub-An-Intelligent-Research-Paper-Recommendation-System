import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperList } from "../components";
import { useLoad } from "../state";

export default function Trending() {
  const t = useLoad(() => api("recommendations/trending"), []);
  return (<>
    <PageHead title="Trending">Subjects that attract more and more readers, and recent papers about them.</PageHead>
    <Loaded from={t}>{(d) => <>
      <p className="tags">{d.topics.map((x) => <Link key={x.topic} className="chip" to={`/explore?topic=${x.topic}`}>{x.name}</Link>)}</p>
      <section className="group">{d.papers.length ? <PaperList papers={d.papers} />
        : <div className="notice"><p>You hide all the growing topics. Unhide some in Interests to see their papers.</p></div>}</section>
    </>}</Loaded>
  </>);
}
