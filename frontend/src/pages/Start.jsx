import { ArrowLeft, ArrowRight, Check } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { FieldTile, RolePicker, TopicPicker } from "../components";
import Deck from "../Deck";
import { look } from "../looks";
import { useApp } from "../state";

const STEPS = ["You", "Fields", "Subjects", "Taste"];

/** The most saved paper of each of the last chosen subjects, so that every click shows a result. */
function Preview({ chosen }) {
  const { topics } = useApp();
  const [papers, setPapers] = useState({});
  const shown = chosen.slice(-3).reverse();
  useEffect(() => { for (const t of shown) if (!papers[t]) api("papers", { params: { topic: t, sort: "saves", size: 1 } }).then((r) => setPapers((p) => ({ ...p, [t]: r.papers[0] })), () => {}); }, [chosen]);
  return <aside className="preview" aria-live="polite"><h3>You could read</h3>
    {shown.length === 0 && <p>Pick a subject to see a paper from it.</p>}
    {shown.filter((t) => papers[t]).map((t) => <div key={t} className="preview-card" style={look(papers[t].field).style}><FieldTile field={papers[t].field} size={16} />
      <p><b>{papers[t].title}</b><small>{topics.find((x) => x.topic === t)?.name}</small></p></div>)}</aside>;
}

/** The window shown after sign-up: who are you, which fields, which subjects, then a few papers to sort. */
export default function Start() {
  const { profile, topics, lists, refresh, leave } = useApp();
  const go = useNavigate();
  const [step, setStep] = useState(0);
  const [role, setRole] = useState("");
  const [fields, setFields] = useState([]);
  const [chosen, setChosen] = useState([]);
  const [deck, setDeck] = useState([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const body = useRef(null);
  useEffect(() => { body.current?.scrollTo(0, 0); body.current?.querySelector("h1")?.focus({ preventScroll: true }); }, [step]);

  const flip = (list, set, x) => set(list.includes(x) ? list.filter((y) => y !== x) : [...list, x]);
  const flipField = (name) => {
    if (fields.includes(name)) setChosen(chosen.filter((t) => topics.find((x) => x.topic === t)?.field_name !== name));
    flip(fields, setFields, name);
  };
  const run = async (action) => { setBusy(true); setError(""); try { await action(); } catch (e) { setError(e.message); } setBusy(false); };
  const finish = () => run(async () => { go("/", { replace: true }); await refresh(); });
  const next = () => step < 2 ? setStep(step + 1) : step === 2 ? run(async () => {
    await api("welcome", { method: "PUT", body: { topics: chosen, role } });
    setDeck((await api("recommendations/for-you", { params: { k: 8 } })).papers);
    setStep(3);
  }) : finish();
  const ready = [true, fields.length > 0, chosen.length > 0 && chosen.length <= 20, true][step];
  const liked = lists.liked.size + lists.watchlist.size;
  const status = [role ? "" : "You can skip this one", fields.length ? "" : "Pick at least one field",
    chosen.length > 20 ? "20 subjects at most" : chosen.length ? `${chosen.length} chosen${chosen.length < 3 ? ", three is ideal" : ""}` : "Pick at least one subject", ""][step];

  return (
    <div className="backdrop"><div className="window" role="dialog" aria-modal="true" aria-labelledby="start-title">
      <ol className="steps">{STEPS.map((name, i) => <li key={name} className={i < step ? "done" : i === step ? "now" : ""} aria-current={i === step ? "step" : undefined}>
        <span>{i < step ? <Check size={14} aria-hidden /> : i + 1}</span>{name}</li>)}</ol>
      <div className="window-body" ref={body} key={step}>
        {step === 0 && <><h1 id="start-title" tabIndex={-1}>Hi {profile.display_name}, what do you do?</h1>
          <p>It decides whether we start with introductions or with the newest research.</p><RolePicker value={role} onPick={setRole} /></>}
        {step === 1 && <><h1 id="start-title" tabIndex={-1}>Which fields interest you?</h1><p>Pick one or more.</p>
          <div className="choices">{[...new Set(topics.map((t) => t.field_name))].map((f) => { const { Icon, style } = look(f); return (
            <button key={f} className="choice" style={style} aria-pressed={fields.includes(f)} onClick={() => flipField(f)}><span className="tile"><Icon size={22} aria-hidden /></span><b>{f}</b></button>); })}</div></>}
        {step === 2 && <><h1 id="start-title" tabIndex={-1}>Now, more precisely</h1><p>These subjects fill your first list. You can change them later in Profile.</p>
          <div className="with-preview"><TopicPicker fields={fields} chosen={chosen} onToggle={(t) => flip(chosen, setChosen, t)} /><Preview chosen={chosen} /></div></>}
        {step === 3 && <><h1 id="start-title" tabIndex={-1}>Would you read this?</h1><p>Drag the card, use the buttons or the arrow keys. A few answers are enough to make your list personal.</p>
          <Deck papers={deck}><h2>{liked ? `Done. We learned from ${liked} paper${liked > 1 ? "s" : ""}.` : "Nothing you liked this time."}</h2>
            <p>{liked ? "Your personal list is ready." : "No problem: your list starts from your subjects."}</p></Deck></>}
      </div>
      <footer className="window-foot">{error && <p className="error" role="alert">{error}</p>}
        {step === 0 || step === 3 ? step === 0 && <button className="link" onClick={leave}>Log out</button> : <button className="btn" onClick={() => setStep(step - 1)}><ArrowLeft size={16} aria-hidden />Back</button>}
        <span aria-live="polite">{status}</span>
        <button className="btn primary" disabled={!ready || busy} onClick={next}>{busy ? "One moment…" : step === 3 ? "See my papers" : "Continue"}<ArrowRight size={16} aria-hidden /></button></footer>
    </div></div>);
}
