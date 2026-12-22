import { Link, useParams } from "react-router-dom";
import { api } from "../api";
import { FieldTile, Loaded, Meta, PaperActions } from "../components";
import { useLoad } from "../state";

const Titles = ({ title, papers }) => papers.length > 0 && <section><h2>{title}</h2><ul className="titles">{papers.map((p) =>
  <li key={p.id}><Link to={`/paper/${p.id}`}>{p.title}</Link><small>{p.topic}</small></li>)}</ul></section>;

export default function Paper() {
  const { id } = useParams();
  const paper = useLoad(() => api(`papers/${id}`), [id]);
  return <Loaded from={paper}>{(p) => (
    <article className="paper-page">
      <FieldTile field={p.field} size={24} /><h1>{p.title}</h1><Meta paper={p} /><p className="paper-actions"><PaperActions paper={p} words /></p>
      <h2>Abstract</h2><p className="abstract">{p.abstract}</p>
      {p.tags.length > 0 && <><h2>Tags from researchers</h2><p className="tags">{p.tags.map((t) => <Link key={t} className="chip" to={`/explore?tag=${encodeURIComponent(t)}`}>{t.replaceAll("_", " ")}</Link>)}</p></>}
      <div className="columns"><Titles title="Close in meaning" papers={p.similar} /><Titles title="Linked by citation" papers={p.linked} /></div>
    </article>)}</Loaded>;
}
