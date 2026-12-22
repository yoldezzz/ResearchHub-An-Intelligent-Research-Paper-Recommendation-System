import { api } from "../api";
import { Legend, Loaded, PageHead, PaperList } from "../components";
import { useLoad } from "../state";

export default function Discover() {
  const found = useLoad(() => api("recommendations/discover"), []);
  return (<>
    <PageHead title="Discover">Topics you don't read yet, close to the ones you do, with good papers to start from.</PageHead>
    <Loaded from={found}>{(d) => d.topics.length ? <><Legend />{d.topics.map((t) => (
      <section key={t.topic} className="group"><h2>{t.name}</h2><p>{t.why}</p><PaperList papers={t.papers} /></section>))}</>
      : <div className="notice"><p>You already read or hide every topic. Unhide some in Interests to discover more.</p></div>}</Loaded>
  </>);
}
