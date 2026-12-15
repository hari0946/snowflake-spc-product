# A note at the top: this file builds all results of the Statistics page by calling the existing routes inside the server; no calculation happens here.
"""All results of the Statistics page for one selection, in two combined answers instead of one request per result.

Each result is produced by running the EXISTING route inside the server, so its status and body are what that route answers: no calculation, filter or
rule lives here. What is new: while one combined request runs, identical database reads are made once and shared (repo.shared_reads). Nothing is kept
after the request, and nothing is saved.

The list of routes is fixed HERE. The caller chooses only the selection, never a path, and no request headers are passed on, so this route cannot be
used to reach anything else."""
# Import asyncio, Python's tool for asynchronous work.
import asyncio
# Import json, used to read the answers.
import json
# Import Any, a type that means "any kind of value".
from typing import Any
# Import urlencode, which turns a query into text for an address.
from urllib.parse import urlencode

# Import the database helper functions.
from app.db import repo

# How many results are calculated at the same time.
CONCURRENCY = 4            # results calculated at the same time (the page used 4 requests at a time)

# The start of the address of every parameter route.
_P = "/api/v1/parameters/{param_id}/"
# The query values that every request takes from the selection.
_STREAM = ("from", "to", "machine_id", "product_id")


# Define the helper that describes one route to call.
def _route(path: str, verb: str = "GET", /, **extra: str) -> tuple[str, str, dict[str, str]]:
    # A description of what the helper returns.
    """(method, path, query): the selection's from / to / machine / product, plus `extra` ('{name}' = filled from the selection)."""
    # Return the method, the address and the query, filled from the selection.
    return verb, path, {**{k: "{" + k + "}" for k in _STREAM}, **extra}


# Define the helper for the statistics routes of a parameter.
def _stats(name: str, **extra: str):
    # Build the route under the statistics address.
    return _route(_P + "stats/" + name, **extra)


# Define the helper for other routes of a parameter.
def _param(name: str, verb: str = "GET", /, **extra: str):
    # Build the route under the parameter address.
    return _route(_P + name, verb, **extra)


# Start the table of quick results.
QUICK = {
    # Mean, median, mode, range and variance.
    "mean": _stats("mean"), "median": _stats("median"), "mode": _stats("mode"), "range": _stats("range", by="all"), "variance": _stats("variance"),
    # Standard deviation, population variance, standard error, variation coefficient and skewness.
    "stddev": _stats("stddev"), "popvar": _stats("population-variance"), "sem": _stats("sem"), "cv": _stats("cv"), "skewness": _stats("skewness"),
    # Kurtosis, the 90th percentile, quartiles and the median absolute deviation.
    "kurtosis": _stats("kurtosis"), "percentile": _stats("percentile", p="90"), "quartiles": _stats("quartiles"), "mad": _stats("mad"),
    # Z-scores and the moving range.
    "zscores": _param("zscores", mode="descriptive"), "movingRange": _param("moving-range"),
    # The intervals for the mean and for sigma.
    "meanCi": _stats("mean-ci", confidence="{confidence}"), "sigmaCi": _stats("sigma-ci", confidence="{confidence}"),
    # The tolerance interval.
    "tolerance": _stats("tolerance-interval", coverage="{coverage}", confidence="{confidence}"),
    # The pooled sigma and the grand mean.
    "pooled": _param("sigma/pooled", subgroup_size="{size}"), "grandMean": _stats("grand-mean", subgroup_size="{size}"),
    # The subgroups and their statistics.
    "subgroups": _param("subgroups", n="{size}"), "subgroupStats": _param("subgroup-stats", subgroup_size="{size}"),
    # The table constants and the sigma estimates.
    "constants": ("GET", "/api/v1/constants/{size}", {}), "sigma": _param("sigma", method="all", subgroup_size="{size}"),
    # The non-normal capability, normality and modified Z-scores.
    "nonNormal": _param("capability/non-normal"), "normality": _param("normality"), "modifiedZ": _param("outliers/modified-z"),
    # The Grubbs and Dixon outlier tests.
    "grubbs": _param("outliers/grubbs"), "dixon": _param("outliers/dixon"),
    # The autocorrelation, independence, runs and trend tests.
    "acf": _param("autocorrelation"), "ljung": _param("independence-test"), "runs": _param("runs-test"), "trend": _param("trend-test"),
}

# Slow on DEV: the fits (calculation time) and the two results that run the stability check (many reads).
# Start the table of slow results.
SLOW = {
    # The prediction interval.
    "prediction": _stats("prediction-interval", confidence="{confidence}"),
    # The capability.
    "capability": _param("capability", subgroup_size="{size}", confidence="{confidence}"),
    # The Box-Cox, Johnson and distribution fits.
    "boxcox": _param("transform/box-cox/fit", "POST"), "johnson": _param("transform/johnson/fit", "POST"), "distFit": _param("distribution-fit", "POST"),
}

# The two groups of results.
GROUPS = {"quick": QUICK, "slow": SLOW}


# Define the function that gives the routes of a group with the selection filled in.
def requests_of(group: str, selection: dict[str, Any]) -> dict[str, tuple[str, str, dict[str, str]]]:
    # A description of the selection values.
    """The group's routes with the selection filled in. `selection`: param_id, from, to, machine_id, product_id, size, confidence, coverage."""
    # Define a helper that fills one query value from the selection.
    def fill(text: str) -> str:
        # Go through each selection value.
        for name, value in selection.items():
            # If the text is the placeholder of that value, do the next line.
            if text == "{" + name + "}":
                # Return the value as text.
                return str(value)
        # Otherwise return the text as it is.
        return text

    # Return the routes, with the address and query filled in.
    return {key: (method, path.format(**selection), {k: fill(v) for k, v in query.items()}) for key, (method, path, query) in GROUPS[group].items()}


# Define the function that calls the application itself for one route.
async def _call(application: Any, method: str, path: str, query: dict[str, str]) -> dict:
    # A description of what it returns.
    """One request to the application itself, in process. Returns {status, body}."""
    # Build the description of the request, in the form the web server understands.
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": method, "scheme": "http", "path": path,
             # Add the raw path, the query, the headers (none) and the client.
             "raw_path": path.encode(), "query_string": urlencode(query).encode(), "root_path": "", "headers": [], "client": ("internal", 0),
             # Add the server.
             "server": ("internal", 80)}
    # Make a place for the answer: the status and the body.
    answer: dict[str, Any] = {"status": None, "body": bytearray()}
    # Remember whether the request body was already given.
    delivered = False

    # Define the function that gives the request body.
    async def receive():
        # Say that the outer variable is changed here.
        nonlocal delivered
        # If the body was already given, do the next line.
        if delivered:
            # Tell that the client has gone.
            return {"type": "http.disconnect"}
        # Remember that the body was given.
        delivered = True
        # Give an empty body.
        return {"type": "http.request", "body": b"", "more_body": False}

    # Define the function that receives the answer parts.
    async def send(message):
        # If this part is the start of the answer, do the next line.
        if message["type"] == "http.response.start":
            # Keep the status.
            answer["status"] = message["status"]
        # If this part is body data, do the next line.
        elif message["type"] == "http.response.body":
            # Add the data to the body.
            answer["body"] += message.get("body", b"")

    # Try to call the application.
    try:
        # Call it and wait for the answer.
        await application(scope, receive, send)
    # If something went wrong, ignore it, because one failed result must not stop the others.
    except Exception:       # noqa: BLE001  an unhandled error is re-raised after the 500 answer was written: one failed result must not fail the others
        # Do nothing.
        pass
    # Try to read the answer.
    try:
        # Return the status and the body read as JSON.
        return {"status": answer["status"], "body": json.loads(bytes(answer["body"]))}
    # If the body is not JSON, do the next lines.
    except ValueError:
        # Return a status 500 with a general error message.
        return {"status": 500, "body": {"code": "INTERNAL_ERROR", "detail": "Internal server error"}}


# Define the function that gets all results of a group.
async def page_statistics(application: Any, group: str, selection: dict[str, Any]) -> dict[str, dict]:
    # Find the routes of the group.
    specs = requests_of(group, selection)
    # Limit how many calls run at the same time.
    limit = asyncio.Semaphore(CONCURRENCY)

    # Define the helper that runs one route.
    async def one(spec):
        # Wait for a free place.
        async with limit:
            # Call the route.
            return await _call(application, *spec)

    # Share identical database reads during these calls.
    with repo.shared_reads():
        # Run all routes together and wait for all answers.
        answers = await asyncio.gather(*(one(s) for s in specs.values()))
    # Return the answers by their names.
    return dict(zip(specs, answers))
