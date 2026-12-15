# Import APIRouter, the tool that groups related web addresses (routes).
from fastapi import APIRouter

# Import the shape of the health answer.
from app.models.schemas import HealthOut

# Create a router for the health route and label it "health" in the documentation.
router = APIRouter(tags=["health"])


# Make a GET route at /health that answers with the health shape.
@router.get("/health", response_model=HealthOut)
# Define the function that runs when someone opens /health; it runs asynchronously so it does not block other requests.
async def health() -> HealthOut:
    # Return the answer "ok" to show the server is alive.
    return HealthOut(status="ok")
