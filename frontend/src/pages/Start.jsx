import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { Background, TopicPicker } from "../components";
import { useApp } from "../state";

/** First visit: preferred topics are required before anything else. */
export default function Start() {
  const { profile, refresh, leave } = useApp();
  const go = useNavigate();
  const [topics, setTopics] = useState([]);
  const [background, setBackground] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const toggle = (id) => setTopics((t) => (t.includes(id) ? t.filter((x) => x !== id) : t.length < 20 ? [...t, id] : t));
  const save = async () => {
    setBusy(true); setError("");
    try { await api("welcome", { method: "PUT", body: { topics, background } }); go("/", { replace: true }); await refresh(); }
    catch (e) { setError(e.message); setBusy(false); }
  };
  return (
    <main className="start">
      <header className="page-head"><h1>Welcome, {profile.display_name}. What do you like to read about?</h1>
        <p>Choose at least one subject; three is a good start. You can change them at any time, and your suggestions will also learn from what you save and like.</p></header>
      <section className="group"><h2>Your background <small>optional</small></h2><p>Your studies, your job or your current project.</p>
        <Background value={background} onChange={setBackground} chosen={topics} onPick={toggle} /></section>
      <section className="group"><h2>Your subjects</h2><TopicPicker chosen={topics} onToggle={toggle} /></section>
      <footer className="start-bar">{error && <p className="error" role="alert">{error}</p>}
        <button className="link" onClick={leave}>Log out</button>
        <span aria-live="polite">{topics.length ? `${topics.length} chosen` : "Choose at least one subject"}</span>
        <button className="btn primary" disabled={!topics.length || busy} onClick={save}>{busy ? "One moment…" : "See my papers"}</button></footer>
    </main>);
}
