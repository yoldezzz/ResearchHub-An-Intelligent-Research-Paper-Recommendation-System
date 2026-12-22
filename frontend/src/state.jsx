import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api, hasToken, setToken, whenExpired } from "./api";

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
  const [saved, setSaved] = useState(new Set());
  const [topics, setTopics] = useState([]);
  const [toast, setToast] = useState(null);

  const refresh = useCallback(async () => {
    const [p, lib] = await Promise.all([api("profile"), api("library")]);
    setProfile(p);
    setSaved(new Set(lib.map((x) => x.id)));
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
  const mark = (id, on) => setSaved((s) => { const n = new Set(s); on ? n.add(id) : n.delete(id); return n; });

  const value = {
    profile, ready, failure, retry: start, saved, topics, toast, setToast, refresh,
    async enter(path, body) {
      const r = await api(path, { method: "POST", body });
      setToken(r.token);
      return refresh();
    },
    async leave() {
      await api("auth/logout", { method: "POST" }).catch(() => {});
      setToken(null);
      setProfile(null);
      setSaved(new Set());
    },
    async toggleSave(paper) {
      const on = !saved.has(paper.id);
      const call = (add) => api(`library/${paper.id}`, add ? { method: "PUT", body: {} } : { method: "DELETE" });
      mark(paper.id, on);
      if (!(await attempt(() => call(on)))) return mark(paper.id, !on);
      setToast({ text: on ? "Saved to your library." : "Removed from your library.",
        undo: () => { mark(paper.id, !on); attempt(() => call(!on)); } });
    },
    async dismiss(paper, putBack) {
      if (!(await attempt(() => api(`dismissed/${paper.id}`, { method: "PUT" })))) return putBack();
      setToast({ text: "We won't suggest this paper again.",
        undo: () => { putBack(); attempt(() => api(`dismissed/${paper.id}`, { method: "DELETE" })); } });
    },
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
