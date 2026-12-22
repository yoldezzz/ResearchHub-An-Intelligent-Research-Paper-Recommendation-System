import { Clock, Heart, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { FieldTile } from "./components";
import { look } from "./looks";
import { useApp } from "./state";

const FAR = 110;   // pixels to drag before the choice counts

/** A stack of papers to sort: left = not for me, right = like, up = watchlist. Mouse, touch, buttons or arrow keys. */
export default function Deck({ papers, onProgress, children }) {
  const { lists, toggle, dismiss } = useApp();
  const [at, setAt] = useState(0);
  const [drag, setDrag] = useState({ x: 0, y: 0 });
  const [leaving, setLeaving] = useState(null);
  const [abstracts, setAbstracts] = useState({});
  const from = useRef(null);
  const paper = papers[at];

  useEffect(() => { for (const p of papers.slice(at, at + 2)) if (!abstracts[p.id]) api(`papers/${p.id}`).then((d) => setAbstracts((a) => ({ ...a, [p.id]: d.abstract })), () => {}); }, [at]);

  const choose = (way) => {
    if (!paper || leaving) return;
    setLeaving(way);
    if (way === "left") dismiss(paper, () => setAt(at));
    else { const kind = way === "right" ? "liked" : "watchlist"; if (!lists[kind].has(paper.id)) toggle(kind, paper); }
    setTimeout(() => { setAt(at + 1); setLeaving(null); setDrag({ x: 0, y: 0 }); onProgress?.(at + 1); }, 220);
  };
  useEffect(() => {
    const key = (e) => {
      const way = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up" }[e.key];
      if (way && !e.target.closest("input, select, textarea")) { e.preventDefault(); choose(way); }
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  });

  if (!paper) return <div className="deck-done">{children}</div>;
  const out = { left: "translate(-120%, 0) rotate(-14deg)", right: "translate(120%, 0) rotate(14deg)", up: "translate(0, -110%)" }[leaving];
  const hint = drag.x > 40 ? "right" : drag.x < -40 ? "left" : drag.y < -40 ? "up" : leaving;
  const up = () => {
    from.current = null;
    if (drag.x > FAR) choose("right"); else if (drag.x < -FAR) choose("left"); else if (drag.y < -FAR) choose("up"); else setDrag({ x: 0, y: 0 });
  };
  return (
    <div className="deck">
      <div className="deck-stack">
        {papers.slice(at, at + 3).reverse().map((p) => {
          const depth = papers.indexOf(p) - at, top = depth === 0;
          return <article key={p.id} className={`deck-card ${top && from.current ? "held" : ""}`} aria-hidden={!top} style={{ ...look(p.field).style,
            transform: top ? out ?? `translate(${drag.x}px, ${drag.y}px) rotate(${drag.x / 28}deg)` : `translateY(${depth * 12}px) scale(${1 - depth * 0.04})`, opacity: top && leaving ? 0 : 1 }}
            onPointerDown={top ? (e) => { from.current = [e.clientX, e.clientY]; e.currentTarget.setPointerCapture(e.pointerId); } : undefined}
            onPointerMove={top ? (e) => from.current && setDrag({ x: e.clientX - from.current[0], y: e.clientY - from.current[1] }) : undefined}
            onPointerUp={top ? up : undefined} onPointerCancel={top ? () => { from.current = null; setDrag({ x: 0, y: 0 }); } : undefined}>
            <p className="deck-topic"><FieldTile field={p.field} />{p.topic}</p><h3>{p.title}</h3><p className="deck-text">{abstracts[p.id] ?? ""}</p>
            {top && hint && <span className={`stamp ${hint}`}>{{ left: "Not for me", right: "Like", up: "Watchlist" }[hint]}</span>}
          </article>;
        })}
      </div>
      <div className="deck-actions">
        <button className="round no" onClick={() => choose("left")} title="Left arrow"><X size={22} aria-hidden />Not for me</button>
        <button className="round later" onClick={() => choose("up")} title="Up arrow"><Clock size={22} aria-hidden />Watchlist</button>
        <button className="round yes" onClick={() => choose("right")} title="Right arrow"><Heart size={22} aria-hidden />Like</button>
      </div>
      <p className="deck-count">{at + 1} of {papers.length}</p>
    </div>);
}
