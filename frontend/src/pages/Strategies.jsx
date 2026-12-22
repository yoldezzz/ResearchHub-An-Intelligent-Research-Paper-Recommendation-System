import { Link } from "react-router-dom";
import { api } from "../api";
import { Bars, Loaded, PageHead } from "../components";
import { useLoad } from "../state";

const Part = ({ code, title, question, where, children }) => <section className="group strategy"><h2>{title} <small>{code}</small></h2><p><i>{question}</i></p>{children}<p className="footnote">On the website: {where}</p></section>;
const upper = (s) => s[0].toUpperCase() + s.slice(1);

export default function Strategies() {
  const data = useLoad(() => api("admin/dashboard"), []);
  return (<>
    <PageHead title="Advanced strategies">All five extend the hybrid engine. Here is what was measured, and what could not be.</PageHead>
    <Loaded from={data}>{(d) => { const before = d.diversity.test["1.0"], after = d.diversity.test[String(d.diversity.chosen_trade)]; return <>
      <Part code="4.1" title="Interest-based" question="What papers best match my existing research interests?" where="Profile, Papers that match your interests.">
        <p>Text only: the hybrid's two text signals (TF-IDF and MiniLM), plus the keywords and topics the reader chose.</p>
        <Bars rows={[["TF-IDF alone", d.quality.content.ndcg], ["MiniLM alone", d.quality.minilm.ndcg]].map(([label, value]) => ({ label, value }))} />
        <p className="footnote">NDCG@10 of each signal alone. The mix with chosen keywords and topics was not measured, because the dataset has no such choices.</p></Part>
      <Part code="4.2" title="Trend-based" question="What research topics are gaining momentum, and which recent publications address them?" where="Trending.">
        <p>{d.trends.rising.length} topics are growing and {d.trends.falling.length} are shrinking. The dataset has no dates, so the order in which papers were added replaces time. It shows interest, not publication. <Link to="/trends">See the curves and forecasts</Link></p></Part>
      <Part code="4.3" title="Discovery" question="What research areas should I explore beyond my current interests?" where="Discover.">
        <p>One topic was hidden from {d.discovery.cases.toLocaleString("en")} researchers. How often is it among the three topics proposed?</p>
        <Bars highlight="combined" rows={Object.entries(d.discovery.test).map(([k, v]) => ({ key: k, label: upper(k), value: v["hit@3"] }))} format={(v) => `${(100 * v).toFixed(0)}%`} /></Part>
      <Part code="4.4" title="Cold start" question="How can the system recommend papers to a new researcher?" where="the window after sign-up, then For you.">
        <p>NDCG@10 for {d.cold_start.new_researchers} researchers kept out of training. This is why sign-up asks for subjects, then for a few likes.</p>
        <Bars rows={["popular papers", "picks 3 topics", "saves 1 paper", "saves 3 papers", "saves 5 papers", "full history"].map((k) => ({ label: upper(k), value: d.cold_start.results[k].ndcg }))} />
        <p className="footnote">The occupation chooses some papers while fewer than 12 are saved (introductions for beginners, newest papers for others). Its effect was not measured: the dataset has no occupations.</p></Part>
      <Part code="4.5" title="Diversity" question="How can the system avoid ten papers on almost the same topic?" where="For you, More variety.">
        <p>Maximal Marginal Relevance (MMR) gives up a little accuracy for more topics in the list.</p>
        <div className="columns"><div><h3>Topics in ten papers</h3><Bars rows={[["Normal list", before.topics_in_list], ["More variety", after.topics_in_list]].map(([label, value]) => ({ label, value }))} format={(v) => v.toFixed(1)} /></div>
          <div><h3>NDCG@10</h3><Bars rows={[["Normal list", before.ndcg], ["More variety", after.ndcg]].map(([label, value]) => ({ label, value }))} /></div></div></Part>
      <section className="group"><h2>Learning from "Not for me"</h2><p>After three refused papers, how many of the next ten are similar to them?</p>
        <div className="columns">{Object.entries(d.dislikes.saved_papers).map(([n, r]) => <div key={n}><h3>With {n} saved papers</h3><Bars format={(v) => v.toFixed(1)}
          rows={[["Not used", r.strengths["0"]], ["Used", r.strengths["3"]]].map(([label, x]) => ({ label, value: x.similar_to_refused_in_10 }))} />
          <p className="footnote">NDCG@10: {r.strengths["0"].ndcg.toFixed(3)} not used, {r.strengths["3"].ndcg.toFixed(3)} used.</p></div>)}</div>
        <p className="footnote">Refusals are simulated by recommended papers that the person never saved, because the dataset has no dislikes.</p></section>
      <section className="group"><h2>Are the explanations true?</h2><p>For {d.explanations.fidelity.cases} recommendations, the papers named in the explanation were removed from the reader's history. The score always fell more than after removing random papers.</p>
        <p className="footnote">Average change: -{d.explanations.fidelity.mean_drop_named_papers.toFixed(2)} points without the named papers, +{Math.abs(d.explanations.fidelity.mean_drop_random_papers).toFixed(2)} without random papers. {(100 * d.explanations.with_at_least_2_model_reasons).toFixed(1)}% of recommendations have at least two reasons used by the model.</p></section>
    </>; }}</Loaded>
  </>);
}
