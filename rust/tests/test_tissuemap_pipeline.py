"""TissueMap pipeline outcome across datasets."""

import logging

import pytest

pipeline_module = pytest.importorskip("mokume.tissuemap.pipeline")
config_module = pytest.importorskip("mokume.tissuemap.config")


def _pipeline(scan_dir, output_dir, n_jobs=1):
    return pipeline_module.TissueMapPipeline(
        config_module.TissueMapConfig(
            input=config_module.InputConfig(scan_dir=scan_dir),
            output=config_module.OutputConfig(output_dir=output_dir),
            n_jobs=n_jobs,
        )
    )


def _datasets(scan_dir, *ds_ids):
    for ds_id in ds_ids:
        (scan_dir / ds_id / "qpx_output").mkdir(parents=True)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_run_reports_failed_datasets(tmp_path, monkeypatch, caplog, n_jobs):
    """Failed datasets fail the run; every dataset still runs and is reported."""
    _datasets(tmp_path / "scan", "PXD1", "PXD2", "PXD3")
    processed = []

    def run_one(_self, ds_id, *_args):
        processed.append(ds_id)
        if ds_id in ("PXD1", "PXD3"):
            raise ValueError("broken input")

    monkeypatch.setattr(pipeline_module.TissueMapPipeline, "_run_one", run_one)
    with caplog.at_level(logging.ERROR, logger="mokume"):
        assert _pipeline(tmp_path / "scan", tmp_path / "out", n_jobs).run() is False

    assert sorted(processed) == ["PXD1", "PXD2", "PXD3"]
    assert "2 of 3 datasets failed: PXD1, PXD3" in caplog.text


def test_run_fails_without_datasets(tmp_path):
    """A scan directory without datasets fails the run."""
    (tmp_path / "scan").mkdir()

    assert _pipeline(tmp_path / "scan", tmp_path / "out").run() is False


def test_run_succeeds_when_every_dataset_runs(tmp_path, monkeypatch):
    """The run succeeds when no dataset raises."""
    _datasets(tmp_path / "scan", "PXD1")
    monkeypatch.setattr(
        pipeline_module.TissueMapPipeline, "_run_one", lambda *_args: None
    )

    assert _pipeline(tmp_path / "scan", tmp_path / "out").run() is True
