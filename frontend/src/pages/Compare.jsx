import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead } from "../components";
import { useLoad } from "../state";

const COLUMNS = [["content", "Content", "Papers whose text resembles yours (TF-IDF)"], ["collaborative", "Collaborative", "Papers that fit your reading pattern (matrix factorization)"],
  ["hybrid", "Hybrid", "All signals combined: the list used in For you"]];

export default function Compare() {
  const result = useLoad(() => api("recommendations/compare"), []);
  return (<>
    <PageHead title="Compare">The same reader, three approaches.</PageHead>
    <Loaded from={result}>{(d) => {
      const ids = Object.fromEntries(COLUMNS.map(([k]) => [k, new Set(d.lists[k].map((p) => p.id))]));
      return <>
        <p className="lead">Content and collaborative agree on {d.shared_content_collaborative} of 10 papers. The hybrid keeps {d.hybrid_from_content} from content and {d.hybrid_from_collaborative} from collaborative.</p>
        <div className="compare">{COLUMNS.map(([key, name, how]) => (
          <section key={key}><h2>{name}</h2><p>{how}</p><ol>{d.lists[key].map((p) => {
            const also = COLUMNS.filter(([k]) => k !== key && ids[k].has(p.id)).map(([, n]) => n.toLowerCase());
            return <li key={p.id}><Link to={`/paper/${p.id}`}>{p.title}</Link><small>{p.topic}{also.length > 0 && <b> · also in {also.join(" and ")}</b>}</small></li>;
          })}</ol></section>))}</div></>;
    }}</Loaded>
  </>);
}
