"""The portable bundle must contain exactly the frozen checkpoint."""

from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from services.inference.deployment import BUNDLE, checked_checkpoint, restore_run


def test_missing_or_modified_checkpoint_is_rejected(tmp_path):
    path = tmp_path / BUNDLE
    reference = {"checkpoint_sha256": sha256(b"original").hexdigest()}
    with pytest.raises(FileNotFoundError):
        checked_checkpoint(path, reference)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad file")
    with pytest.raises(ValueError, match="frozen hash"):
        checked_checkpoint(path, reference)
    path.write_bytes(b"original")
    assert checked_checkpoint(path, reference) == path


def test_restore_reuses_finished_release_without_new_run(tmp_path):
    client = Mock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="2")
    client.search_runs.return_value = [SimpleNamespace(info=SimpleNamespace(run_id="restored"))]
    reference = {"run_id": "source", "checkpoint_sha256": sha256(b"approved").hexdigest()}
    assert restore_run(client, tmp_path, reference) == "restored"
    client.create_run.assert_not_called()
    client.log_artifact.assert_not_called()
