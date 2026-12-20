"""Keep optional W&B reporting failures from interrupting training."""

import json
from pathlib import Path
from datetime import datetime, timezone


class TrainingTracker:
    def __init__(self, wandb, logger, metrics_path):
        self.wandb = wandb
        self.logger = logger
        self.metrics_path = Path(metrics_path)
        self.enabled = True

    def call(self, operation, callback):
        """Attempt an SDK operation once; stop using a failed service."""
        if not self.enabled:
            return None
        try:
            return callback()
        except Exception:
            self.enabled = False
            self.logger.warning(
                "W&B %s failed; disabling W&B uploads for the rest of this run. "
                "Training and checkpointing will continue. Scalar metrics are "
                "saved to %s; validation media remain in the evaluations directory.",
                operation, self.metrics_path, exc_info=True,
            )
            return None

    def log(self, data, *, step):
        # Persist before attempting upload, including the record that triggers a
        # service failure. Do not hide local disk errors as W&B failures.
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "metrics": data,
        }
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        self.call("log", lambda: self.wandb.log(data, step=step))

    def log_media(self, key, factory, *, step):
        # Media construction can itself invoke the SDK. Avoid it entirely once
        # tracking fails, while the caller continues saving local images/GIFs.
        self.call("media log", lambda: self.wandb.log({key: factory()}, step=step))

    def finish(self):
        self.call("finish", self.wandb.finish)
