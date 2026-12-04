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
def test_run_reports_a_failed_dataset(tmp_path, monkeypatch, caplog, n_jobs):
    """One failed dataset fails the run; the other datasets still run."""
    _datasets(tmp_path / "scan", "PXD1", "PXD2")
    processed = []

    def run_one(_self, ds_id, *_args):
        processed.append(ds_id)
        if ds_id == "PXD2":
            raise ValueError("broken input")

    monkeypatch.setattr(pipeline_module.TissueMapPipeline, "_run_one", run_one)
    with caplog.at_level(logging.ERROR, logger="mokume"):
        assert not _pipeline(tmp_path / "scan", tmp_path / "out", n_jobs).run()

    assert sorted(processed) == ["PXD1", "PXD2"]
    assert "1 of 2 datasets failed: PXD2" in caplog.text


def test_run_fails_without_datasets(tmp_path):
    """A scan directory without datasets fails the run."""
    (tmp_path / "scan").mkdir()

    assert not _pipeline(tmp_path / "scan", tmp_path / "out").run()


def test_run_succeeds_when_every_dataset_runs(tmp_path, monkeypatch):
    """The run succeeds when no dataset raises."""
    _datasets(tmp_path / "scan", "PXD1")
    monkeypatch.setattr(
        pipeline_module.TissueMapPipeline, "_run_one", lambda *_args: None
    )

    assert _pipeline(tmp_path / "scan", tmp_path / "out").run()
