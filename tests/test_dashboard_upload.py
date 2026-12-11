import base64
import io
import json

import pytest
from PIL import Image

from services.dashboard.upload import queue_photo


def photo():
    stream = io.BytesIO()
    Image.new("RGB", (12, 12)).save(stream, "PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


@pytest.mark.parametrize("policy", ["utk_cal", "midpoint"])
def test_staged_reference_contains_policy_not_image(tmp_path, policy):
    sent = []
    uid = queue_photo(photo(), policy, tmp_path, lambda payload, host: sent.append(json.loads(payload)))
    assert sent[0]["source"] == "sim-dashboard-" + policy.replace("_", "-")
    assert sent[0]["image_ref"] == uid + ".png"
    assert (tmp_path / (uid + ".png")).is_file()


def test_invalid_upload_is_not_published(tmp_path):
    with pytest.raises(ValueError):
        queue_photo("data:image/png;base64,eA==", "utk_cal", tmp_path, lambda *_: pytest.fail())
    assert not list(tmp_path.iterdir())
