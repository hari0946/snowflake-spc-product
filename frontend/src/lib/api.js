// The only place that talks to the backend. Success bodies are {data, meta}; errors are {code, detail, ...}.

export class ApiError extends Error {
  constructor(status, code, detail, extra = {}) {
    super(detail || code);
    this.extra = extra;
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.detail = detail || code;
  }
}

export function buildUrl(path, query = {}) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v === undefined || v === null || v === '') continue;
    (Array.isArray(v) ? v : [v]).forEach((x) => q.append(k, String(x)));
  }
  const s = q.toString();
  return s ? `${path}?${s}` : path;
}

async function send(url, options) {
  let res;
  try {
    res = await fetch(url, options);
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new ApiError(0, 'NETWORK', 'The server cannot be reached. Check that the backend is running.');
  }
  let json = null;
  try { json = await res.json(); } catch { /* not JSON: handled below */ }
  if (!res.ok) {
    if (res.status === 401 && !String(url).startsWith('/api/v1/auth/')) window.dispatchEvent(new Event('ordyn:unauthenticated'));     // the login ended: the page shows the log in screen
    if (!json && res.status >= 500) throw new ApiError(res.status, 'NETWORK', 'The server cannot be reached. Check that the backend is running.');
    throw new ApiError(res.status, json?.code || `HTTP_${res.status}`, json?.detail || `The server answered ${res.status}.`, json || {});
  }
  if (!json || !('data' in json)) throw new ApiError(res.status, 'BAD_RESPONSE', 'The server sent an answer this page cannot read.');
  return json;
}

export async function request(path, { query, body, method, signal, headers } = {}) {
  return send(buildUrl(path, query), {
    method: method || (body ? 'POST' : 'GET'),
    headers: body ? { 'Content-Type': 'application/json', ...headers } : headers,
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
}

/** Sends one file as multipart form data (field "file"). This WRITES: use it only for an action the person asked for. */
export async function uploadFile(path, file, { query } = {}) {
  const form = new FormData();
  form.append('file', file);
  return send(buildUrl(path, query), { method: 'POST', body: form });
}
