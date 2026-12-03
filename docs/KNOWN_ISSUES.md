# Known issues

## Fix before the Warnings page

### 1. Re-checking signals deletes acknowledgements and notes (bug)

When signals of a time range are saved again, the stored signals of that range are deleted and the new evaluation is inserted
(`repo._insert_signals`). An acknowledgement, cause, action text, verification and closing record are copied back only when the **same**
signal (point, rule, side) is detected again. If it is not detected again, the row and all of these are lost. Rows that are saved again also
get a new `SIGNAL_ID`.

This happens through the chart signals request, `GET /api/v1/charts/{chart_id}/signals`. The same saving code is also reached from
`GET /api/v1/charts/{chart_id}/status`, `GET /api/v1/lines/{line_id}/status` and `GET /api/v1/charts/{chart_id}/adjustment-audit`
(found by reading and tracing the code).

- Reproduced in memory: `backend/tests/test_stability_read_only.py::test_chart_signals_request_keeps_the_notes_of_a_signal_that_is_not_detected_again`
  (marked as an expected failure; remove the mark with the fix).
- Not affected: the capability and prediction-interval requests. Their stability check saves nothing.

## Check before real use of Upload

### A new parameter's ID is not checked against existing IDs (possible risk, not reproduced)

`POST /api/v1/readings/csv` adds a new parameter with only the machine and tag, and Snowflake numbers `PARAM_ID` automatically. Snowflake does not enforce
that IDs are unique. SPC_APP.DEV holds IDs 1 and 101 to 2001; if some were entered by hand, automatic numbering could give an ID that is already in use, and
the new readings would then be read as that parameter's too. It could not be told from a read-only look which ID comes next. The upload route does not check this.

## Fix before real use

### 2. Everyone with an account can do everything, and anyone can create an account (login added 2026-12-02)

Real login now exists (`backend/app/auth_session.py`, `backend/app/api/accounts.py`): every `/api/` request needs a login, and the account behind the
request is the identity in the audit log; the old `X-User` / `X-Role` headers count for nothing while `AUTH_REQUIRED` is on (it is on unless `APP_CONFIG`
switches it off: the tests do). By the product owner's decision a new account is allowed in at once and can do everything, including override roles.
So **whoever can reach the server's address can create an account and change limits, exclude readings or approve revisions**. Before the app is reachable
from a network: put approval, invitations or roles in front of Create account. Also open: no password reset, no way to remove an account or a login
from the app, wrong-password counting is per process (it resets when the server restarts), and the cookie is `Secure` only over https.
Logins are saved in `APP_SESSION` as a hash of their token (12 hours, or 30 days with "Keep me logged in") and are looked up at most every 30 seconds.

### 3. The minimum-readings override setting can skip the role check

With `ALLOW_MIN_N_OVERRIDE` on, `GET /api/v1/parameters/{param_id}/capability?min_n=...` needs no headers and no `quality_manager` role
(`backend/app/api/capability.py`). A reason is still required. The audit entry then records `test-environment` for a missing name or role.

The setting is off unless `APP_CONFIG` sets it. Any non-empty text turns it **on**, including `"false"` and `"0"` (`appconfig.get_flag` applies
`bool()` to the value). The same parsing is used for every other switch read by `get_flag`.

### Audit entries cannot be trusted for who did it

Because of issues 2 and 3, the names and roles in audit entries (`AUDIT_LOG`), including `CAPABILITY_MIN_OVERRIDE`, **cannot be trusted** until
sign-in is secure.
