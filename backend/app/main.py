# Import os, used to read environment variables.
import os
# Import a tool that runs code at start and stop of the app.
from contextlib import asynccontextmanager
# Import Path, the tool for file and folder names.
from pathlib import Path

# Import FastAPI, the tool that builds the web application.
from fastapi import FastAPI
# Import StaticFiles, which serves the built web page.
from fastapi.staticfiles import StaticFiles

# Import the executor module that runs calculations.
from app import executor
# Import the function that sets up the error answers.
from app.errors import register_error_handlers
# Import the database helpers.
from app.db import repo
# Import all the route files of the API.
from app.api import accounts, logic as logic_api, advisor, basic_stats, capability, charts, distribution_checks, events, exclusions, inference, health, msa, multivariate, previews, rules as rules_api, run_length, supporting, parameters, readings, readings_csv, subgroups


# Mark the next function as the one that runs when the app starts and stops.
@asynccontextmanager
# Define it; the app calls it once at start.
async def lifespan(_: FastAPI):
    # Import the app settings, only when needed.
    from app import appconfig
    # Check the settings at start and stop at once if one would change the numbers.
    appconfig.validate_startup()                      # fail fast on a setting that would change the numbers
    # Start the pool of worker processes.
    executor.start_pool()
    # Let the app run; the next lines run when it stops.
    yield
    # Stop the pool of worker processes.
    executor.shutdown_pool()
    # Close the database connections.
    repo.close_pool()


# Create the web application with its title and version.
app = FastAPI(title="SPC API", version="0.1.0", lifespan=lifespan)
# Import the login check that every request passes through.
from app.auth_session import AuthMiddleware   # noqa: E402  every /api request needs a login, except register, login and 'who am I'
# Add the login check to the app.
app.add_middleware(AuthMiddleware)
# Set up the error answers.
register_error_handlers(app)


# Import the JSON answer type.
from fastapi.responses import JSONResponse as _JSONResponse
# Import the error for wrong counts.
from app.spc.charts_attribute import InvalidCounts as _InvalidCounts


# Say that the next function answers when wrong counts are found.
@app.exception_handler(_InvalidCounts)
# Define the function that answers the error.
async def _invalid_counts(_, exc):
    # Answer with status 400 and a code and message.
    return _JSONResponse(status_code=400, content={"code": "INVALID_COUNTS", "detail": str(exc)})
# Add the health route.
app.include_router(health.router)
# Add the account routes.
app.include_router(accounts.router)
# Add the readings routes.
app.include_router(readings.router)
# Add the CSV readings upload routes.
app.include_router(readings_csv.router)
# Add the inspections upload routes.
app.include_router(readings_csv.inspections_router)
# Add the events upload routes.
app.include_router(readings_csv.events_router)
# Add the defects upload routes.
app.include_router(readings_csv.defects_router)
# Add the records upload routes.
app.include_router(readings_csv.records_router)
# Add the parameters routes.
app.include_router(parameters.router)
# Add the charts routes.
app.include_router(charts.router)
# Add the chart advisor routes.
app.include_router(advisor.router)
# Add the basic statistics routes.
app.include_router(basic_stats.router)
# Add the Z-score routes.
app.include_router(basic_stats.zscore_router)
# Add the subgroup routes.
app.include_router(subgroups.router)
# Add the chart subgroup routes.
app.include_router(subgroups.chart_router)
# Add the subgroup constants routes.
app.include_router(subgroups.constants_router)
# Add the exclusions routes.
app.include_router(exclusions.router)
# Go through the groups of logic routes.
for _r in (logic_api.charts, logic_api.signals, logic_api.lines, logic_api.params, logic_api.calc, logic_api.exceptions):
    # Add each of them.
    app.include_router(_r)
# Add the exclusions routes of parameters.
app.include_router(exclusions.param_router)
# Add the events routes.
app.include_router(events.router)
# Add the multivariate routes.
app.include_router(multivariate.router)
# Add the preview routes.
app.include_router(previews.router)
# Add the capability routes.
app.include_router(capability.router)
# Add the quality routes.
app.include_router(capability.quality_router)
# Add the capability calculator routes.
app.include_router(capability.calc_router)
# Add the distribution check routes.
app.include_router(distribution_checks.router)
# Add the distribution analysis routes.
app.include_router(distribution_checks.analysis)
# Add the inference routes.
app.include_router(inference.router)
# Add the inference calculator routes.
app.include_router(inference.calc)
# Add the inference quality routes.
app.include_router(inference.quality)
# Add the measurement system routes.
app.include_router(msa.router)
# Add the measurement system calculator routes.
app.include_router(msa.calc)
# Add the run length routes.
app.include_router(run_length.router)
# Add the run length calculator routes.
app.include_router(run_length.calc)
# Add the rule set routes.
app.include_router(run_length.rule_sets)
# Add the rules routes.
app.include_router(rules_api.router)
# Go through the supporting route groups.
for _r in (supporting.sampling, supporting.reliab, supporting.assets, supporting.calc, supporting.doe):
    # Add each of them.
    app.include_router(_r)


# Define the function that serves the built web page.
def mount_static(application: FastAPI, directory: str | os.PathLike | None = None) -> bool:
    # A description: it serves the built web page at the root address.
    """Serve the built React app from `directory` (default: env STATIC_DIR or /srv/static) at '/'.
    Mounted LAST so /health and /api/v1 keep priority; skipped when the folder does not exist
    (local development without a frontend build)."""
    # Find the folder of the built page, from the argument, the environment or /srv/static.
    path = Path(directory if directory is not None else os.environ.get("STATIC_DIR", "/srv/static"))
    # If the folder does not exist, do the next line.
    if not path.is_dir():
        # Return False because nothing was served.
        return False
    # Mount the folder at the root address so the page is served.
    application.mount("/", StaticFiles(directory=path, html=True), name="static")
    # Return True because the page is served.
    return True


# Call the function so the built page is served when it exists.
mount_static(app)
