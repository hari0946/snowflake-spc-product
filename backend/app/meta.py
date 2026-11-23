from datetime import datetime, timezone

from app.models.schemas import Meta
from app.spc.constants import CONSTANTS_VERSION
from app.spc.prepare import PrepareCounts


def build_meta(query_id: str, counts: PrepareCounts | None = None) -> Meta:
    """computed_at is read here (routes may use the clock; app/spc/ may not)."""
    return Meta(
        n_used=counts.n_used if counts else 0,
        n_excluded=counts.n_excluded if counts else 0,
        n_null=counts.n_null if counts else 0,
        constants_version=CONSTANTS_VERSION,
        computed_at=datetime.now(timezone.utc),
        query_id=query_id,
    )
