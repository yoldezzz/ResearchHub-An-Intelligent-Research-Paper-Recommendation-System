import { api } from "../api";
import { Loaded, PageHead, Spark } from "../components";
import { useLoad } from "../state";

const Grid = ({ title, topics }) => <section className="group"><h2>{title}</h2><div className="trend-grid">{topics.map((x) => (
  <section key={x.topic}><h3>{x.name}</h3><p><b>{x["before_%"]}% to {x["recent_%"]}%</b> of papers added</p>
    <Spark values={x["series_%"]} forecast={x["forecast_%"]} label={x.name} /></section>))}</div></section>;

export default function Trends() {
  const data = useLoad(() => api("admin/dashboard"), []);
  return (<>
    <PageHead title="Trends and forecast">Each topic's share of the papers added to CiteULike, and the forecast for the next slice.</PageHead>
    <Loaded from={data}>{(d) => <>
      <Grid title={`Growing: ${d.trends.rising.length} topics`} topics={d.trends.rising} /><Grid title={`Shrinking: ${d.trends.falling.length} topics`} topics={d.trends.falling} />
      <p className="footnote">The dataset has no dates. Papers are cut into 40 equal slices in the order they were added, so this shows interest among CiteULike users, not how much was published.</p>
    </>}</Loaded>
  </>);
}
