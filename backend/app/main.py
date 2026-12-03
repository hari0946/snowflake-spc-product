import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import executor
from app.errors import register_error_handlers
from app.db import repo
from app.api import accounts, logic as logic_api, advisor, basic_stats, capability, charts, distribution_checks, events, exclusions, inference, health, msa, multivariate, previews, rules as rules_api, run_length, supporting, parameters, readings, readings_csv, subgroups


@asynccontextmanager
async def lifespan(_: FastAPI):
    from app import appconfig
    appconfig.validate_startup()                      # fail fast on a setting that would change the numbers
    executor.start_pool()
    yield
    executor.shutdown_pool()
    repo.close_pool()


app = FastAPI(title="SPC API", version="0.1.0", lifespan=lifespan)
from app.auth_session import AuthMiddleware   # noqa: E402  every /api request needs a login, except register, login and 'who am I'
app.add_middleware(AuthMiddleware)
register_error_handlers(app)


from fastapi.responses import JSONResponse as _JSONResponse
from app.spc.charts_attribute import InvalidCounts as _InvalidCounts


@app.exception_handler(_InvalidCounts)
async def _invalid_counts(_, exc):
    return _JSONResponse(status_code=400, content={"code": "INVALID_COUNTS", "detail": str(exc)})
app.include_router(health.router)
app.include_router(accounts.router)
app.include_router(readings.router)
app.include_router(readings_csv.router)
app.include_router(readings_csv.inspections_router)
app.include_router(readings_csv.events_router)
app.include_router(readings_csv.defects_router)
app.include_router(readings_csv.records_router)
app.include_router(parameters.router)
app.include_router(charts.router)
app.include_router(advisor.router)
app.include_router(basic_stats.router)
app.include_router(basic_stats.zscore_router)
app.include_router(subgroups.router)
app.include_router(subgroups.chart_router)
app.include_router(subgroups.constants_router)
app.include_router(exclusions.router)
for _r in (logic_api.charts, logic_api.signals, logic_api.lines, logic_api.params, logic_api.calc, logic_api.exceptions):
    app.include_router(_r)
app.include_router(exclusions.param_router)
app.include_router(events.router)
app.include_router(multivariate.router)
app.include_router(previews.router)
app.include_router(capability.router)
app.include_router(capability.quality_router)
app.include_router(capability.calc_router)
app.include_router(distribution_checks.router)
app.include_router(distribution_checks.analysis)
app.include_router(inference.router)
app.include_router(inference.calc)
app.include_router(inference.quality)
app.include_router(msa.router)
app.include_router(msa.calc)
app.include_router(run_length.router)
app.include_router(run_length.calc)
app.include_router(run_length.rule_sets)
app.include_router(rules_api.router)
for _r in (supporting.sampling, supporting.reliab, supporting.assets, supporting.calc, supporting.doe):
    app.include_router(_r)


def mount_static(application: FastAPI, directory: str | os.PathLike | None = None) -> bool:
    """Serve the built React app from `directory` (default: env STATIC_DIR or /srv/static) at '/'.
    Mounted LAST so /health and /api/v1 keep priority; skipped when the folder does not exist
    (local development without a frontend build)."""
    path = Path(directory if directory is not None else os.environ.get("STATIC_DIR", "/srv/static"))
    if not path.is_dir():
        return False
    application.mount("/", StaticFiles(directory=path, html=True), name="static")
    return True


mount_static(app)
