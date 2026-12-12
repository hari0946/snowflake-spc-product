# SPC eval check: results

Source: "Ordyn SPC eval implementation checklist" (PDF) and `Downloads\spc-app`.
Run on 2026-12-07, on a scratch copy of `spc-app`. The download is unchanged.

## Step 1. Prerequisites

| Item | Result | Detail |
|---|---|---|
| Python 3.11 or later | PASS | 3.12.10 |
| Backend contains `spc_core` 1.2.0 and the matching app | PASS for `spc-app`, **FAIL for our project** | `spc-app` has `spc_core` 1.2.0. Our `backend/` has no `spc_core`; its formulas are in `app/spc/` |
| `pip install -r backend/requirements-dev.txt` | PASS | installed in a separate environment |
| Dev Snowflake account with scripts 00–06 on `SPC_DB` | Not met at first, set up later | there was no `SPC_DB`; created in step 6 |
| `SPC_ADMIN` user and `snowsql` | PARTLY | role `SPC_ADMIN` exists; `snowsql` is not installed |

## Step 2. Bring the eval suite into our repo

**Result: FAIL, nothing copied into our repo.** Tried on a scratch copy of our backend: all 5 eval modules
stop at import (`cannot import name 'ApiError' from 'app.errors'`; ours is `AppError`). The evals also need
`spc_core` and services that we do not have. The checklist allows changing only the import lines, which is
not enough here. No branch or pull request was made (no commit without your word).

## Step 3. In-process evals (run on `spc-app`, not on our project)

| Check | Expected | Got | Result |
|---|---|---|---|
| `python -m pytest` | 0 failed (542 passed, 1 skipped) | 558 passed, 0 failed, 0 skipped | PASS |
| `python -m evals` | 262 PASS, 35 NOT_RUN | 262 PASS, 35 NOT_RUN | PASS |
| Catalogue `docs/EVALS.md` | unchanged | unchanged | PASS |
| `mypy evals app` | Success | 26 errors in 8 files; **after the fix: Success** | FAIL, then PASS |

By layer: core 208/208, service 41/41, handler 13/13. Critical evals: 98 of 128 passed; the other 30 are
Snowflake evals (step 6). The mypy failure is not caused by the mypy version (1.19.1 gives the same 26;
1.10.1 gives 65). The errors were in `spc_core`, `evals` and `tests` (see "Fixes made" at the end).

## Step 4. Domain review and sign-off

Sign-off not done: this needs your quality engineer. Below is a check of **our product** against the
expected values of the same evals, area by area. The first check found 8 differences; they were then fixed
on 2026-12-07 at your request.

| Area | Evals | Match (first) | Match (after fix) | Differ | Not comparable |
|---|---:|---:|---:|---:|---:|
| Constants | 18 | 18 | 18 | 0 | 0 |
| Subgroup statistics | 10 | 8 | 9 | 0 | 1 |
| Sigma | 3 | 3 | 3 | 0 | 0 |
| Control limits | 7 | 7 | 7 | 0 | 0 |
| Capability | 10 | 7 | 10 | 0 | 0 |
| Empirical rule | 7 | 0 | 0 | 0 | 7 |
| DPMO | 10 | 9 | 10 | 0 | 0 |
| Nelson rules | 58 | 53 | 56 | 0 | 2 |
| **Total compared** | **123** | **105** | **113** | **0** | **10** |

Not compared (174 evals): quality gates 71, guarded workflow 14, charts 21 and application logic 24 are
written for `spc-app`'s own gates, API and fake database; the 44 Snowflake-side evals test `spc-app`'s own
SQL (see step 6).

### The 8 fixes

| Eval | Case | Before | Now | Was it against our own sheet or tests? |
|---|---|---|---|---|
| SUB-05 | no subgroup has 2 readings | returned with no range | rejected (a short subgroup beside full ones is still shown) | yes, 2 tests |
| CAP-C01, C02 | short-term sigma level | not reported | new field `sigma_level_st` = 3 × Cpk; `sigma_level` unchanged | no |
| CAP-C07 | capability ratio when sigma is 0 | 0 | no value | **yes, guardrail 93.2** |
| DPM-C07 | every opportunity defective | no message | `ALL_OPPORTUNITIES_DEFECTIVE` | no |
| NEL-20 | 2 of 3 beyond 2σ with 2 points (and 4 of 5 with 4) | waited for a full window | fires | **yes, guardrails 176.2, 177.2** |
| NEL-29 | exactly on 1σ, 15-in-a-row rule | broke the run | counts as within | **yes, item and guardrail 182, items 117–118** |
| NEL-45 | misspelled rule setting | ignored | rejected | no |

Code changed: `app/spc/{subgroups,capability,rules}.py`, `app/services/capability.py`,
`app/models/capability.py`, and the tests that stated the old behaviour. Full backend tests: 4809 passed,
0 failed, 5 expected failures. Two tests (`test_g64_6`, `test_g168_4`) failed with a login error before and
after these fixes; the cause was `monkeypatch.undo()` removing the shared test setup, fixed in `tests/conftest.py`.
No saved chart rule in `SPC_APP.DEV` has any setting, so none is affected by the new rejection.

**Decision, 7 December 2026:** where our own sheets or tests said otherwise, we follow the evals.
This is not the quality engineer's sign-off of the expected values (step 4 above).

One convention still differs in all run rules: our engine signals **every** point while a pattern continues,
`spc-app` records **one episode**. The rule matches above group consecutive signals into one episode.

The 10 not comparable: the 68-95-99.7 (empirical rule) check, 7 evals, is not in our product; SUB-08,
NEL-48 and NEL-55 depend on how `spc-app` is built.

## Step 5. Merge gate in CI

**Not done.** Our repo cannot run these evals yet (step 2), step 4 is not signed off, and adding CI needs a
commit. The checklist's trial was run locally on a copy of `spc-app`: changing `CAP-C02` cp 2.0 to 2.1 made
the run fail on `CAP-C02` (exit code 1). PASS for that trial only.

## Step 6. Snowflake evals

**PASS: 35 of 35, not passed 0.** Run on 2026-12-07 on a new `SPC_DB` database (approved by you), from
`spc_core.zip` sha256 `e1991d8fe4164e48c4d931f9332cfcb3ea4b1f9da280dd6ff3af89af00ee2845`.
These test `spc-app`'s Snowflake code, not our product.

| Group | CHT | DH | DQ | GLD | PRC | RUL | SEC | SG |
|---|---|---|---|---|---|---|---|---|
| Passed | 4/4 | 5/5 | 7/7 | 3/3 | 4/4 | 3/3 | 3/3 | 6/6 |

Seed checks matched the README: 135 subgroups, 25.02528 / 0.09880 / 0.0395, 8 episodes all `OK`.

**One SQL fix needed** (now also made in the download).
`03_spc_tables.sql`, column `dpmo`: Snowflake rejects it because the formula returns `NUMBER(31,6)` for a
`FLOAT` column. Fix: wrap the formula in `(...)::FLOAT`.

**Left out on purpose:** the service user `SPC_API_USER`, turning on the 3 tasks, and the account-wide
`EXECUTE TASK` grant. `snowsql` is not installed, so the scripts were run statement by statement from Python.
The stream guard was applied; the task was suspended before the run and was left suspended.

**What changed on the account:** added database `SPC_DB`; roles `SPC_API_SVC`, `SPC_ENGINEER`,
`SPC_OPERATOR`, `SPC_QUALITY_ENGINEER`; X-Small warehouses `SPC_API_WH`, `SPC_INGEST_WH`, `SPC_TASK_WH`
(suspend after 60 s). The existing role `SPC_ADMIN` gained access to these. `SPC_APP` and the users are
unchanged. Seed and eval test data remain in `SPC_DB`.

## Step 7. Every deploy and release gate

Deploy stage and nightly run: **not set up** (there is no CI pipeline). Release gate: **not met yet.**

| Check | Result |
|---|---|
| In-process evals 262 of 262 | passed here, but not in CI and not on a release commit |
| Snowflake evals 35 of 35 | PASS |
| Critical evals 128 of 128 | PASS (98 in-process, 30 Snowflake) |
| Engine self-test shown by `/readyz` | not checked (the `spc-app` API is not deployed) |
| Release owner sign-off | not done |

## Step 8. Do the evals catch defects? (on a copy of `spc-app`)

| Deliberate break | Caught? | Result |
|---|---|---|
| `d2(5)` raised by 1% | yes | 28 FAIL, 1 ERROR |
| Rule 1 made non-strict | yes | `NEL-03`, `NEL-47` failed |

**Bug found in the runner:** on Windows, `python -m evals` stops with `UnicodeEncodeError` while printing
failures when the output is redirected to a file. Fixed (below).

## Fixes made to `Downloads\spc-app` (2026-12-07)

The original is kept in `Downloads\spc-app_before_fix`. No expected value was changed.

| Bug | Fix | Files |
|---|---|---|
| `dpmo` column rejected by Snowflake | formula cast to `FLOAT` | `snowflake/03_spc_tables.sql` |
| Runner crashed on Windows | output set to UTF-8 | `evals/__main__.py` |
| 26 mypy errors | type annotations and null checks | `spc_core` (nelson, capability, gates), `evals` (rules, gates), `tests` (fakes, test_api_services) |

Checked after the fix: mypy Success; pytest 558 passed; evals 262 PASS, 35 NOT_RUN; catalogue unchanged;
the broken-`d2` run finishes without crashing. `spc_core.zip` was rebuilt (sha256
`8e72773051a1da00b2b15575dfaddf0b22dd2763a9a61dcea9c11ec116ef38be`), redeployed to `SPC_DB`, and the
Snowflake evals passed again, 35 of 35.

