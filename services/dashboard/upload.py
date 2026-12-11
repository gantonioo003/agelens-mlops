"""Stage one bounded local upload for the existing MQTT ingestion worker."""
import base64
import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from services.ingest.contract import MAX_IMAGE, Event, Rejected, image_bytes


def queue_photo(contents, policy, directory=Path("/uploads"), publisher=None, *, reference_age=None):
    if reference_age is not None and (type(reference_age) is not int or not 0 <= reference_age <= 120):
        raise Rejected("invalid_reference_age")
    if policy not in {"utk_cal", "midpoint"} or not isinstance(contents, str):
        raise Rejected("invalid_upload")
    header, _, encoded = contents.partition(",")
    suffix = {"data:image/png;base64": "png", "data:image/jpeg;base64": "jpg"}.get(header)
    if not suffix or len(encoded) > 4 * ((MAX_IMAGE + 2) // 3):
        raise Rejected("invalid_upload")
    data = base64.b64decode(encoded, validate=True)
    uid = str(uuid4())
    path = directory / f"{uid}.{suffix}"
    for stale in directory.glob("*"):
        if stale.suffix in {".png", ".jpg"} and stale.is_file() and stale.stat().st_mtime < time.time() - 86400:
            stale.unlink(missing_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    try:
        image_bytes(directory, path.name)
        event = Event(1, uid, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                      f"sim-dashboard-{policy.replace('_', '-')}", path.name, hashlib.sha256(data).hexdigest(),
                      reference_age)
        if publisher is None:
            from services.ingest.simulator import publish
            publisher = publish
        publisher(event.payload(), "broker")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return uid
