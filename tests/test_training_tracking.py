"""A dead tracking service must not stop optimizer/checkpoint progress."""

import json
import logging
from unittest.mock import Mock

import pytest

from src.utils.training_tracking import TrainingTracker


def make_tracker(tmp_path):
    sdk = Mock()
    tracker = TrainingTracker(sdk, logging.getLogger(__name__), tmp_path / "metrics.jsonl")
    return tracker, sdk


def read_metrics(tracker):
    return [json.loads(line) for line in tracker.metrics_path.read_text().splitlines()]


def test_connection_loss_preserves_failed_and_future_steps(tmp_path, caplog):
    tracker, sdk = make_tracker(tmp_path)
    sdk.log.side_effect = [None, ConnectionResetError("Connection lost")]
    checkpoints = []
    for step in range(1, 5):
        tracker.log({"training/loss": 1 / step, "training/lr": 1e-5}, step=step)
        checkpoints.append(step)
    tracker.finish()
    assert checkpoints == [1, 2, 3, 4]
    assert [r["step"] for r in read_metrics(tracker)] == checkpoints
    assert read_metrics(tracker)[1]["metrics"]["training/loss"] == 0.5
    assert sdk.log.call_count == 2
    sdk.finish.assert_not_called()
    assert not tracker.enabled
    assert caplog.text.count("disabling W&B uploads") == 1
    assert str(tracker.metrics_path) in caplog.text


@pytest.mark.parametrize("operation", ["init", "experiment artifact"])
def test_startup_failure_keeps_local_metrics(tmp_path, operation):
    tracker, sdk = make_tracker(tmp_path)
    failed = Mock(side_effect=RuntimeError("service exited"))
    tracker.call(operation, failed)
    tracker.log({"training/loss": 0.1}, step=1)
    assert read_metrics(tracker)[0]["metrics"] == {"training/loss": 0.1}
    sdk.log.assert_not_called()


def test_media_failure_does_not_block_local_export_or_future_metrics(tmp_path):
    tracker, sdk = make_tracker(tmp_path)
    factory = Mock(side_effect=BrokenPipeError("service exited"))
    tracker.log_media("validation/image", factory, step=1)
    local_media = tmp_path / "image.png"
    local_media.write_bytes(b"local media")
    tracker.log_media("validation/image", factory, step=2)
    tracker.log({"validation/chamfer": 0.2}, step=2)
    factory.assert_called_once()
    assert local_media.read_bytes() == b"local media"
    assert read_metrics(tracker)[0]["metrics"] == {"validation/chamfer": 0.2}


def test_healthy_tracking_still_uploads_and_finishes(tmp_path):
    tracker, sdk = make_tracker(tmp_path)
    factory = Mock(return_value="media")
    tracker.log({"loss": 0.3}, step=4)
    tracker.log_media("image", factory, step=4)
    tracker.finish()
    assert sdk.log.call_count == 2
    sdk.log.assert_called_with({"image": "media"}, step=4)
    sdk.finish.assert_called_once()
    assert tracker.enabled


def test_shutdown_failure_is_nonfatal(tmp_path):
    tracker, sdk = make_tracker(tmp_path)
    sdk.finish.side_effect = ConnectionResetError("Connection lost")
    tracker.finish()
    assert not tracker.enabled


def test_existing_local_metrics_are_appended(tmp_path):
    tracker, _ = make_tracker(tmp_path)
    tracker.log({"loss": 0.3}, step=4)
    restarted, _ = make_tracker(tmp_path)
    restarted.log({"loss": 0.2}, step=5)
    assert [r["step"] for r in read_metrics(restarted)] == [4, 5]


def test_local_disk_errors_are_not_misreported_as_wandb_failures(tmp_path):
    tracker, sdk = make_tracker(tmp_path)
    tracker.metrics_path = tmp_path / "missing_directory" / "metrics.jsonl"
    with pytest.raises(FileNotFoundError):
        tracker.log({"loss": 1.0}, step=1)
    assert tracker.enabled
    sdk.log.assert_not_called()


def test_user_interrupt_is_not_swallowed(tmp_path):
    tracker, sdk = make_tracker(tmp_path)
    sdk.log.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        tracker.log({"loss": 1.0}, step=1)
