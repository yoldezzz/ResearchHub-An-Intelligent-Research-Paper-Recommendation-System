// Small wrapper around fetch: adds the login token and turns errors into readable messages.
let token = null;
try { token = localStorage.getItem("token"); } catch { /* storage may be blocked */ }
let onExpired = () => {};

export const hasToken = () => Boolean(token);
export const whenExpired = (f) => { onExpired = f; };
export function setToken(value) {
  token = value;
  try { value ? localStorage.setItem("token", value) : localStorage.removeItem("token"); } catch { /* ignore */ }
}

export async function api(path, { method = "GET", body, params } = {}) {
  const query = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {}))
    for (const one of [v].flat()) if (one !== "" && one != null && one !== false) query.append(k, one);
  const headers = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body) headers["Content-Type"] = "application/json";
  let r;
  try {
    r = await fetch(`/api/${path}${query.size ? `?${query}` : ""}`, { method, headers, body: body && JSON.stringify(body) });
  } catch {
    throw new Error("The server is not answering. Check that scripts/serve.py is running.");
  }
  if (r.status === 204) return null;
  const data = await r.json().catch(() => null);
  if (r.ok) return data;
  if (r.status === 401 && token) { setToken(null); onExpired(); }
  const detail = data?.detail;
  const error = new Error(Array.isArray(detail) ? detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join(". ")
    : detail || "The server could not complete this request.");
  error.status = r.status;
  throw error;
}
