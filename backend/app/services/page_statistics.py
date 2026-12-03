"""All results of the Statistics page for one selection, in two combined answers instead of one request per result.

Each result is produced by running the EXISTING route inside the server, so its status and body are what that route answers: no calculation, filter or
rule lives here. What is new: while one combined request runs, identical database reads are made once and shared (repo.shared_reads). Nothing is kept
after the request, and nothing is saved.

The list of routes is fixed HERE. The caller chooses only the selection, never a path, and no request headers are passed on, so this route cannot be
used to reach anything else."""
import asyncio
import json
from typing import Any
from urllib.parse import urlencode

from app.db import repo

CONCURRENCY = 4            # results calculated at the same time (the page used 4 requests at a time)

_P = "/api/v1/parameters/{param_id}/"
_STREAM = ("from", "to", "machine_id", "product_id")


def _route(path: str, verb: str = "GET", /, **extra: str) -> tuple[str, str, dict[str, str]]:
    """(method, path, query): the selection's from / to / machine / product, plus `extra` ('{name}' = filled from the selection)."""
    return verb, path, {**{k: "{" + k + "}" for k in _STREAM}, **extra}


def _stats(name: str, **extra: str):
    return _route(_P + "stats/" + name, **extra)


def _param(name: str, verb: str = "GET", /, **extra: str):
    return _route(_P + name, verb, **extra)


QUICK = {
    "mean": _stats("mean"), "median": _stats("median"), "mode": _stats("mode"), "range": _stats("range", by="all"), "variance": _stats("variance"),
    "stddev": _stats("stddev"), "popvar": _stats("population-variance"), "sem": _stats("sem"), "cv": _stats("cv"), "skewness": _stats("skewness"),
    "kurtosis": _stats("kurtosis"), "percentile": _stats("percentile", p="90"), "quartiles": _stats("quartiles"), "mad": _stats("mad"),
    "zscores": _param("zscores", mode="descriptive"), "movingRange": _param("moving-range"),
    "meanCi": _stats("mean-ci", confidence="{confidence}"), "sigmaCi": _stats("sigma-ci", confidence="{confidence}"),
    "tolerance": _stats("tolerance-interval", coverage="{coverage}", confidence="{confidence}"),
    "pooled": _param("sigma/pooled", subgroup_size="{size}"), "grandMean": _stats("grand-mean", subgroup_size="{size}"),
    "subgroups": _param("subgroups", n="{size}"), "subgroupStats": _param("subgroup-stats", subgroup_size="{size}"),
    "constants": ("GET", "/api/v1/constants/{size}", {}), "sigma": _param("sigma", method="all", subgroup_size="{size}"),
    "nonNormal": _param("capability/non-normal"), "normality": _param("normality"), "modifiedZ": _param("outliers/modified-z"),
    "grubbs": _param("outliers/grubbs"), "dixon": _param("outliers/dixon"),
    "acf": _param("autocorrelation"), "ljung": _param("independence-test"), "runs": _param("runs-test"), "trend": _param("trend-test"),
}

# Slow on DEV: the fits (calculation time) and the two results that run the stability check (many reads).
SLOW = {
    "prediction": _stats("prediction-interval", confidence="{confidence}"),
    "capability": _param("capability", subgroup_size="{size}", confidence="{confidence}"),
    "boxcox": _param("transform/box-cox/fit", "POST"), "johnson": _param("transform/johnson/fit", "POST"), "distFit": _param("distribution-fit", "POST"),
}

GROUPS = {"quick": QUICK, "slow": SLOW}


def requests_of(group: str, selection: dict[str, Any]) -> dict[str, tuple[str, str, dict[str, str]]]:
    """The group's routes with the selection filled in. `selection`: param_id, from, to, machine_id, product_id, size, confidence, coverage."""
    def fill(text: str) -> str:
        for name, value in selection.items():
            if text == "{" + name + "}":
                return str(value)
        return text

    return {key: (method, path.format(**selection), {k: fill(v) for k, v in query.items()}) for key, (method, path, query) in GROUPS[group].items()}


async def _call(application: Any, method: str, path: str, query: dict[str, str]) -> dict:
    """One request to the application itself, in process. Returns {status, body}."""
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": method, "scheme": "http", "path": path,
             "raw_path": path.encode(), "query_string": urlencode(query).encode(), "root_path": "", "headers": [], "client": ("internal", 0),
             "server": ("internal", 80)}
    answer: dict[str, Any] = {"status": None, "body": bytearray()}
    delivered = False

    async def receive():
        nonlocal delivered
        if delivered:
            return {"type": "http.disconnect"}
        delivered = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            answer["status"] = message["status"]
        elif message["type"] == "http.response.body":
            answer["body"] += message.get("body", b"")

    try:
        await application(scope, receive, send)
    except Exception:       # noqa: BLE001  an unhandled error is re-raised after the 500 answer was written: one failed result must not fail the others
        pass
    try:
        return {"status": answer["status"], "body": json.loads(bytes(answer["body"]))}
    except ValueError:
        return {"status": 500, "body": {"code": "INTERNAL_ERROR", "detail": "Internal server error"}}


async def page_statistics(application: Any, group: str, selection: dict[str, Any]) -> dict[str, dict]:
    specs = requests_of(group, selection)
    limit = asyncio.Semaphore(CONCURRENCY)

    async def one(spec):
        async with limit:
            return await _call(application, *spec)

    with repo.shared_reads():
        answers = await asyncio.gather(*(one(s) for s in specs.values()))
    return dict(zip(specs, answers))
