import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import { ThemeButton } from "../App";
import { FieldTile } from "../components";
import { look } from "../looks";
import { useApp } from "../state";

// Examples of the kinds of reasons the site gives
const SAMPLES = [["Neuroscience", "Brain Imaging", "You chose the topic Brain Imaging."], ["Web, Search & Text", "Recommender Systems", "7 of the 50 researchers most like you saved it."],
  ["Machine Learning & Statistics", "Machine Learning", "It shares key terms with your papers."]];
const DEMO_FIELDS = { recsys: "Web, Search & Text", neuro: "Neuroscience", vision: "Machine Learning & Statistics", genetics: "Gene Regulation & Disease", social: "Social Science, Education & HCI" };

export default function Welcome() {
  const { enter } = useApp();
  const go = useNavigate();
  const [demos, setDemos] = useState([]);
  const [mode, setMode] = useState("register");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => { api("auth/demos").then(setDemos).catch((e) => setError(e.message)); }, []);

  const run = async (path, body, then) => {
    setBusy(true); setError("");
    try { await enter(path, body); go(then); } catch (e) { setError(e.message); setBusy(false); }
  };
  const submit = (e) => {
    e.preventDefault();
    const body = Object.fromEntries(new FormData(e.target));
    run(`auth/${mode}`, body, "/");
  };
  return (
    <div className="welcome">
      <header><p className="wordmark">ResearchHub</p><ThemeButton /></header>
      <main>
        <section>
          <h1>Find your next paper, and know why it was chosen.</h1>
          <p className="lead">Tell us what you study. ResearchHub learns from what you save and like, and gives a reason for every suggestion.</p>
          <div className="fan" aria-hidden="true">{SAMPLES.map(([field, topic, why]) => <div key={topic} style={look(field).style}><FieldTile field={field} /><b>{topic}</b><small>{why}</small></div>)}</div>
          <h2>Look around as a real researcher</h2>
          <p>Each demo opens a private copy of an anonymous reading list from the CiteULike dataset.</p>
          <div className="demos">{demos.map((d) => <button key={d.key} className="demo" style={look(DEMO_FIELDS[d.key]).style} disabled={busy} onClick={() => run(`auth/demo/${d.key}`, undefined, "/")}><FieldTile field={DEMO_FIELDS[d.key]} />{d.name.replace(" researcher", "")}</button>)}</div>
        </section>
        <section className="panel" aria-label="Account">
          <div className="segmented" role="group" aria-label="Choose">{[["register", "Create account"], ["login", "Log in"]].map(([k, l]) =>
            <button key={k} aria-pressed={mode === k} onClick={() => { setMode(k); setError(""); }}>{l}</button>)}</div>
          <form onSubmit={submit} key={mode}>
            {mode === "register" && <label>Your name<input name="display_name" required maxLength={60} autoComplete="name" /></label>}
            <label>Username<input name="username" required minLength={3} maxLength={30} pattern="[A-Za-z0-9_.\-]+" title="Letters, numbers, dots, dashes and underscores" autoComplete="username" autoCapitalize="none" /></label>
            <label>Password<input name="password" type="password" required minLength={mode === "register" ? 8 : 1} maxLength={128} autoComplete={mode === "register" ? "new-password" : "current-password"} />
              {mode === "register" && <small>At least 8 characters</small>}</label>
            {error && <p className="error" role="alert">{error}</p>}
            <button className="btn primary" disabled={busy}>{busy ? "One moment…" : mode === "register" ? "Create account" : "Log in"}</button>
          </form>
        </section>
      </main>
    </div>);
}
