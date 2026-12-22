import { api } from "../api";
import { FieldTile, Loaded, PageHead, PaperList } from "../components";
import { useLoad } from "../state";

export default function Discover() {
  const found = useLoad(() => api("recommendations/discover"), []);
  return (<>
    <PageHead title="Discover">What could you explore beyond your usual subjects? New topics close to yours, with good papers to start from.</PageHead>
    <Loaded from={found}>{(d) => d.topics.length ? d.topics.map((t) => (
      <section key={t.topic} className="group"><h2 className="with-tile"><FieldTile field={t.field} />{t.name}</h2><p>{t.why}</p><PaperList papers={t.papers} cards /></section>))
      : <div className="notice"><p>You already read or hide every topic. Unhide some in Profile to discover more.</p></div>}</Loaded>
  </>);
}
