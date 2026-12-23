import { BarChart3, Bookmark, Compass, LineChart, ListOrdered, LogOut, MessageCircleQuestion, Moon, Search, Sparkles, Sun, Table2, TrendingUp, UserRound, WandSparkles } from "lucide-react";
import { useEffect, useState } from "react";
import { HashRouter, Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { AppProvider, useApp } from "./state";
import Ask from "./pages/Ask";
import Dataset from "./pages/Dataset";
import Discover from "./pages/Discover";
import Explore from "./pages/Explore";
import ForYou from "./pages/ForYou";
import Inspect from "./pages/Inspect";
import Interests from "./pages/Interests";
import Library from "./pages/Library";
import Paper from "./pages/Paper";
import Results from "./pages/Results";
import Start from "./pages/Start";
import Strategies from "./pages/Strategies";
import Trending from "./pages/Trending";
import Trends from "./pages/Trends";
import Welcome from "./pages/Welcome";

const NAV = [["/", "For you", Sparkles], ["/discover", "Discover", Compass], ["/trending", "Trending", TrendingUp], ["/explore", "Explore", Search], ["/ask", "Ask", MessageCircleQuestion],
  ["/library", "Library", Bookmark], ["/interests", "Profile", UserRound]];
const ADMIN_NAV = [["/", "Results", BarChart3], ["/dataset", "Dataset", Table2], ["/inspect", "How it decides", ListOrdered], ["/strategies", "Strategies", WandSparkles], ["/trends", "Trends", LineChart], ["/explore", "Explore", Search]];

export function ThemeButton() {
  const system = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  const [theme, setTheme] = useState(document.documentElement.dataset.theme || system);
  const next = theme === "dark" ? "light" : "dark";
  return <button className="btn icon" aria-label={`Use the ${next} theme`} title={`Use the ${next} theme`} onClick={() => {
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* ignore */ }
    setTheme(next);
  }}>{theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}</button>;
}

function Toast() {
  const { toast, setToast } = useApp();
  return <div className="toast-area" role="status">{toast && <div className="toast">{toast.text}
    {toast.undo && <button className="link" onClick={() => { toast.undo(); setToast(null); }}>Undo</button>}</div>}</div>;
}

function Shell() {
  const { profile, ready, failure, retry, leave } = useApp();
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
    // on a phone the menu scrolls sideways: keep the current page visible in it
    const link = document.querySelector("nav a.active");
    if (link) link.parentElement.scrollLeft = link.offsetLeft - link.parentElement.offsetLeft - 16;
  }, [pathname, profile]);
  if (failure) return <main className="center"><div className="notice" role="alert"><p>{failure}</p><button className="btn" onClick={retry}>Try again</button></div></main>;
  if (!ready) return <main className="center" aria-busy="true"><p className="wordmark">ResearchHub</p></main>;
  if (!profile) return <Welcome />;
  if (profile.needs_welcome) return <Start />;
  return (
    <div className="shell">
      <aside><p className="wordmark">ResearchHub</p>
        <nav aria-label="Main">{(profile.is_admin ? ADMIN_NAV : NAV).map(([to, label, Icon]) => <NavLink key={to} to={to} end={to === "/"}><Icon size={18} aria-hidden />{label}</NavLink>)}</nav>
        <div className="account"><p><b>{profile.display_name}</b>{profile.is_demo && <small>Demo profile</small>}{profile.is_admin && <small>Technical view</small>}</p>
          <ThemeButton /><button className="btn icon" onClick={leave} aria-label="Log out" title="Log out"><LogOut size={17} /></button></div></aside>
      <main><Routes>
        {profile.is_admin ? <>
          <Route path="/" element={<Results />} /><Route path="/inspect" element={<Inspect />} /><Route path="/trends" element={<Trends />} />
          <Route path="/dataset" element={<Dataset />} /><Route path="/strategies" element={<Strategies />} />
        </> : <>
          <Route path="/" element={<ForYou />} /><Route path="/discover" element={<Discover />} /><Route path="/trending" element={<Trending />} />
          <Route path="/ask" element={<Ask />} /><Route path="/library" element={<Library />} /><Route path="/interests" element={<Interests />} />
        </>}
        <Route path="/explore" element={<Explore />} /><Route path="/paper/:id" element={<Paper />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes></main>
    </div>);
}

export default function App() {
  return <AppProvider><HashRouter><Shell /></HashRouter><Toast /></AppProvider>;
}
