import { Link } from "react-router-dom";
import { api } from "../api";
import { Loaded, PageHead, PaperCard } from "../components";
import { useApp, useLoad } from "../state";

export default function Library() {
  const { saved, setToast } = useApp();
  const lib = useLoad(() => api("library"), []);
  const setRead = async (p, is_read) => {
    try { await api(`library/${p.id}`, { method: "PUT", body: { is_read } }); lib.reload(); } catch (e) { setToast({ text: e.message }); }
  };
  return (<>
    <PageHead title="Library">The papers you saved. Every recommendation starts from this list.</PageHead>
    <Loaded from={lib}>{(all) => {
      const rows = all.filter((p) => saved.has(p.id));
      return rows.length === 0 ? <div className="notice"><p>Your library is empty. Save a few papers to get personal recommendations.</p><Link className="btn primary" to="/explore">Explore papers</Link></div>
        : <><p className="count">{rows.length} papers, {rows.filter((p) => p.is_read).length} read</p><div className="papers">{rows.map((p) => (
          <PaperCard key={p.id} paper={p}><label className="switch"><input type="checkbox" checked={p.is_read} onChange={(e) => setRead(p, e.target.checked)} />Read</label></PaperCard>))}</div></>;
    }}</Loaded>
  </>);
}
