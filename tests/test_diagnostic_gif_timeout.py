import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts/eval/run_physics_statistical_eval.py"
SPEC = importlib.util.spec_from_file_location("statistical_eval_gif_timeout", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def render_case(tmp_path):
    pred = tmp_path / "prediction"
    raw = tmp_path / "raw"
    metrics = tmp_path / "metrics"
    recon = metrics / "sample/model/reconstruction/metrics.json"
    pred.mkdir()
    raw.mkdir()
    recon.parent.mkdir(parents=True)
    recon.write_text('{"summary": {}}')
    (raw / "behave_metadata.json").write_text('{}')
    args = SimpleNamespace(
        render_diagnostic_gifs=True, frames_dir=None, dataset_kind="humoto",
        force_diagnostic_gifs=False, force=False, diagnostic_gif_render_size=512,
        diagnostic_gif_fps=0, dry_run=False, diagnostic_gif_timeout=0.2,
    )
    return args, pred, raw, metrics, recon


def test_hung_renderer_times_out_without_discarding_metrics(render_case, monkeypatch, capsys):
    args, pred, raw, metrics, recon = render_case
    real_run = MODULE.run

    def hanging_renderer(cmd, **kwargs):
        assert kwargs["timeout"] == args.diagnostic_gif_timeout
        real_run([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)

    monkeypatch.setattr(MODULE, "run", hanging_renderer)
    MODULE.render_statistical_diagnostic_gifs(args, "sample", "model", pred, raw, raw, metrics)
    assert recon.read_text() == '{"summary": {}}'
    assert not (pred / "diagnostic_gif_source.json").exists()
    assert "Continuing evaluation" in capsys.readouterr().out


def test_successful_renderer_records_provenance(render_case, monkeypatch):
    args, pred, raw, metrics, recon = render_case
    monkeypatch.setattr(MODULE, "run", lambda cmd, **kwargs: None)
    MODULE.render_statistical_diagnostic_gifs(args, "sample", "model", pred, raw, raw, metrics)
    provenance = json.loads((pred / "diagnostic_gif_source.json").read_text())
    assert provenance["sample"] == "sample"
    assert provenance["model_tag"] == "model"
    assert recon.exists()


def test_humoto_gif_renders_when_reconstruction_metrics_were_skipped(render_case, monkeypatch, capsys):
    args, pred, raw, metrics, recon = render_case
    recon.write_text(json.dumps({"summary": {
        "reconstruction_skipped": True,
        "reconstruction_skip_reason": "test timeout",
    }}))
    calls = []
    monkeypatch.setattr(MODULE, "run", lambda cmd, **kwargs: calls.append((cmd, kwargs)))

    MODULE.render_statistical_diagnostic_gifs(args, "sample", "model", pred, raw, raw, metrics)

    assert len(calls) == 1
    assert "--no-diagnostic-artifacts" in calls[0][0]
    assert (pred / "diagnostic_gif_source.json").is_file()
    assert "despite skipped reconstruction metrics" in capsys.readouterr().out
