import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api, hasToken, setToken, whenExpired } from "./api";

// Where each kind of paper list lives in the API, and what we say when it changes
export const KINDS = {
  saved: { path: "library", on: "Saved to your library.", off: "Removed from your library." },
  liked: { path: "marks/liked", on: "Liked. We'll suggest more like this.", off: "Like removed." },
  watchlist: { path: "marks/watchlist", on: "Added to your watchlist.", off: "Removed from your watchlist." },
};
const NONE = { saved: new Set(), liked: new Set(), watchlist: new Set() };

const Ctx = createContext(null);
export const useApp = () => useContext(Ctx);

/** Loads data and tracks loading / error. A slow old answer never replaces a newer one. */
export function useLoad(load, deps) {
  const [state, set] = useState({ loading: true });
  const run = useRef(0);
  const reload = useCallback(() => {
    const id = ++run.current;
    set((s) => ({ ...s, loading: true, error: null }));
    load().then((data) => id === run.current && set({ data }), (error) => id === run.current && set({ error }));
  }, deps);
  useEffect(() => { reload(); return () => { run.current++; }; }, [reload]);
  return { ...state, reload };
}

export function AppProvider({ children }) {
  const [profile, setProfile] = useState(null);
  const [ready, setReady] = useState(!hasToken());
  const [failure, setFailure] = useState(null);
  const [lists, setLists] = useState(NONE);
  const [refused, setRefused] = useState([]);      // during this visit; tells For you that its list is out of date
  const [topics, setTopics] = useState([]);
  const [toast, setToast] = useState(null);

  const refresh = useCallback(async () => {
    const [p, lib] = await Promise.all([api("profile"), api("library")]);
    if (p.interests.role === undefined) throw new Error("The server is still running an older version. In its terminal press Ctrl+C, run python scripts/serve.py again, then reload this page.");
    setProfile(p);
    setLists(Object.fromEntries(Object.keys(KINDS).map((k) => [k, new Set(lib.filter((x) => x[k]).map((x) => x.id))])));
    return p;
  }, []);

  const start = useCallback(() => {
    setFailure(null);
    api("topics").then(setTopics).catch((e) => setFailure(e.message));
    if (hasToken()) refresh().catch((e) => e.status !== 401 && setFailure(e.message)).finally(() => setReady(true));
  }, [refresh]);

  useEffect(() => { whenExpired(() => setProfile(null)); start(); }, [start]);
  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 6000);
    return () => clearTimeout(t);
  }, [toast]);

  const attempt = async (action) => {
    try { await action(); return true; } catch (e) { setToast({ text: e.message }); return false; }
  };
  const mark = (kind, id, on) => setLists((s) => { const n = new Set(s[kind]); on ? n.add(id) : n.delete(id); return { ...s, [kind]: n }; });

  const value = {
    profile, ready, failure, retry: start, lists, refused, topics, toast, setToast, refresh,
    async enter(path, body) {
      const r = await api(path, { method: "POST", body });
      setToken(r.token);
      try { return await refresh(); } catch (e) { setFailure(e.message); throw e; }
    },
    async leave() {
      await api("auth/logout", { method: "POST" }).catch(() => {});
      setToken(null);
      setProfile(null);
      setLists(NONE);
    },
    async toggle(kind, paper) {
      const on = !lists[kind].has(paper.id);
      const call = (add) => api(`${KINDS[kind].path}/${paper.id}`, add ? { method: "PUT", body: kind === "saved" ? {} : undefined } : { method: "DELETE" });
      mark(kind, paper.id, on);
      if (!(await attempt(() => call(on)))) return mark(kind, paper.id, !on);
      setToast({ text: KINDS[kind][on ? "on" : "off"], undo: () => { mark(kind, paper.id, !on); attempt(() => call(!on)); } });
    },
    async dismiss(paper, putBack) {
      if (!(await attempt(() => api(`dismissed/${paper.id}`, { method: "PUT" })))) return putBack();
      setRefused((r) => [...r, paper.id]);
      setToast({ text: "Got it. You'll see fewer papers like this.",
        undo: () => { putBack(); setRefused((r) => r.filter((id) => id !== paper.id)); attempt(() => api(`dismissed/${paper.id}`, { method: "DELETE" })); } });
    },
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
