# Import datetime and timezone to read the current time in UTC.
from datetime import datetime, timezone

# Import the shape of the meta information.
from app.models.schemas import Meta
# Import the version of the SPC constants used in the answer.
from app.spc.constants import CONSTANTS_VERSION
# Import the counts of readings used, excluded and empty.
from app.spc.prepare import PrepareCounts


# Define the function that builds the meta information of an answer.
def build_meta(query_id: str, counts: PrepareCounts | None = None) -> Meta:
    # A note that the time is read here, because routes may use the clock but the calculation code may not.
    """computed_at is read here (routes may use the clock; app/spc/ may not)."""
    # Return the meta information.
    return Meta(
        # Say how many readings were used (0 if there are no counts).
        n_used=counts.n_used if counts else 0,
        # Say how many readings were excluded.
        n_excluded=counts.n_excluded if counts else 0,
        # Say how many readings were empty.
        n_null=counts.n_null if counts else 0,
        # Say which version of the constants was used.
        constants_version=CONSTANTS_VERSION,
        # Say when the answer was computed, in UTC.
        computed_at=datetime.now(timezone.utc),
        # Say which database query produced the answer.
        query_id=query_id,
    )
