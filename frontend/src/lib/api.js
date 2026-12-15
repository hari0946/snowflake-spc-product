// The only place that talks to the backend. Success bodies are {data, meta}; errors are {code, detail, ...}.

// Export ApiError, a special error type that carries the details of a failed backend call.
export class ApiError extends Error {
  // Run when an ApiError is created, with the status number, a code, a message and any extra details.
  constructor(status, code, detail, extra = {}) {
    // Create the normal error with the message (or the code if there is no message).
    super(detail || code);
    // Keep the extra details.
    this.extra = extra;
    // Give the error the name "ApiError".
    this.name = 'ApiError';
    // Keep the HTTP status number.
    this.status = status;
    // Keep the error code.
    this.code = code;
    // Keep the message, using the code if there is none.
    this.detail = detail || code;
  }
}

// Export buildUrl, which adds query parameters to a path.
export function buildUrl(path, query = {}) {
  // Create an empty set of query parameters.
  const q = new URLSearchParams();
  // Go through each name and value in the query.
  for (const [k, v] of Object.entries(query)) {
    // Skip values that are missing or empty.
    if (v === undefined || v === null || v === '') continue;
    // Add each value; a list value is added once per item.
    (Array.isArray(v) ? v : [v]).forEach((x) => q.append(k, String(x)));
  }
  // Turn the parameters into text such as "a=1&b=2".
  const s = q.toString();
  // Return the path with "?" and the parameters, or just the path when there are none.
  return s ? `${path}?${s}` : path;
}

// Define send(), the single place that calls the backend and checks the answer.
async function send(url, options) {
  // Declare a variable for the response.
  let res;
  // Try to make the call.
  try {
    // Call the backend with fetch and keep the response.
    res = await fetch(url, options);
  // If the call itself fails (no connection)...
  } catch (e) {
    // ...pass on a cancel by the page unchanged.
    if (e.name === 'AbortError') throw e;
    // Otherwise throw a friendly error saying the server cannot be reached.
    throw new ApiError(0, 'NETWORK', 'The server cannot be reached. Check that the backend is running.');
  }
  // Prepare a variable for the answer body.
  let json = null;
  // Try to read the body as JSON; if it is not JSON, carry on and handle it below.
  try { json = await res.json(); } catch { /* not JSON: handled below */ }
  // If the backend answered with an error status...
  if (!res.ok) {
    // When a login has ended (401 outside the auth calls), tell the whole page so it can show the log-in screen.
    if (res.status === 401 && !String(url).startsWith('/api/v1/auth/')) window.dispatchEvent(new Event('ordyn:unauthenticated'));     // the login ended: the page shows the log in screen
    // If the body is not JSON and the server failed (500 or more), report that the server cannot be reached.
    if (!json && res.status >= 500) throw new ApiError(res.status, 'NETWORK', 'The server cannot be reached. Check that the backend is running.');
    // Otherwise throw an error with the code and message the backend sent, or a general message.
    throw new ApiError(res.status, json?.code || `HTTP_${res.status}`, json?.detail || `The server answered ${res.status}.`, json || {});
  }
  // If the answer has no "data" part, throw an error saying the answer cannot be read.
  if (!json || !('data' in json)) throw new ApiError(res.status, 'BAD_RESPONSE', 'The server sent an answer this page cannot read.');
  // Return the answer body.
  return json;
}

// Export request, the function the pages call to ask the backend for something.
export async function request(path, { query, body, method, signal, headers } = {}) {
  // Send the call to the full address built from the path and query.
  return send(buildUrl(path, query), {
    // Use the given method, or POST when there is a body and GET when there is not.
    method: method || (body ? 'POST' : 'GET'),
    // Send JSON headers when there is a body, otherwise only the given headers.
    headers: body ? { 'Content-Type': 'application/json', ...headers } : headers,
    // Turn the body into JSON text, or send nothing.
    body: body ? JSON.stringify(body) : undefined,
    // Pass the cancel signal so the page can stop the request.
    signal,
  });
}

/** Sends one file as multipart form data (field "file"). This WRITES: use it only for an action the person asked for. */
// Export uploadFile, which sends one file to the backend.
export async function uploadFile(path, file, { query } = {}) {
  // Create a form to hold the file.
  const form = new FormData();
  // Put the file into the form under the name "file".
  form.append('file', file);
  // Send the form with POST and return the answer.
  return send(buildUrl(path, query), { method: 'POST', body: form });
}
