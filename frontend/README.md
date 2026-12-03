# ordyn frontend (React + Tailwind)

Built so far: the **Statistics** page.

```
npm install
npm run dev                      # http://localhost:5173, /api is proxied to http://127.0.0.1:8001
VITE_API_TARGET=http://127.0.0.1:8002 npm run dev    # against the in-memory test backend
npm test                         # unit and page tests (mocked fetch)
npm run e2e                      # browser test in Microsoft Edge; needs the dev server and a backend
npm run build
```

In-memory test backend (from `backend/`): `python -m tests.ui_fake_server --port 8002`.
**Tests with mocked or in-memory data do not verify Snowflake** (SQL, schema, roles or real readings).
The browser test expects the demo data of that test backend.
On Windows, run `npm test` from a path with an uppercase drive letter (`C:\...`); with `c:\...` Vitest loads twice and fails.
