import { BarChart3, Bookmark, Columns3, Compass, LogOut, Moon, Search, SlidersHorizontal, Sparkles, Sun, TrendingUp } from "lucide-react";
import { useEffect, useState } from "react";
import { HashRouter, Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { AppProvider, useApp } from "./state";
import Compare from "./pages/Compare";
import Discover from "./pages/Discover";
import Explore from "./pages/Explore";
import ForYou from "./pages/ForYou";
import Interests from "./pages/Interests";
import Library from "./pages/Library";
import Paper from "./pages/Paper";
import Results from "./pages/Results";
import Trending from "./pages/Trending";
import Welcome from "./pages/Welcome";

const NAV = [["/", "For you", Sparkles], ["/discover", "Discover", Compass], ["/trending", "Trending", TrendingUp], ["/explore", "Explore", Search],
  ["/library", "Library", Bookmark], ["/interests", "Interests", SlidersHorizontal], ["/compare", "Compare", Columns3], ["/results", "Results", BarChart3]];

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
  return (
    <div className="shell">
      <aside><p className="wordmark">ResearchHub</p>
        <nav aria-label="Main">{NAV.map(([to, label, Icon]) => <NavLink key={to} to={to} end={to === "/"}><Icon size={18} aria-hidden />{label}</NavLink>)}</nav>
        <div className="account"><p><b>{profile.display_name}</b>{profile.is_demo && <small>Demo profile</small>}</p>
          <ThemeButton /><button className="btn icon" onClick={leave} aria-label="Log out" title="Log out"><LogOut size={17} /></button></div></aside>
      <main><Routes>
        <Route path="/" element={<ForYou />} /><Route path="/discover" element={<Discover />} /><Route path="/trending" element={<Trending />} />
        <Route path="/explore" element={<Explore />} /><Route path="/library" element={<Library />} /><Route path="/interests" element={<Interests />} />
        <Route path="/compare" element={<Compare />} /><Route path="/results" element={<Results />} /><Route path="/paper/:id" element={<Paper />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes></main>
    </div>);
}

export default function App() {
  return <AppProvider><HashRouter><Shell /></HashRouter><Toast /></AppProvider>;
}
