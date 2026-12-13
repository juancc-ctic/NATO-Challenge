from src.config import load_config
from src.tracker import _tracker_config


def test_tracker_config_injects_project_root(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("project:\n  root: .\n", encoding="utf-8")

    cfg = load_config(path)
    tracker_cfg = _tracker_config(cfg)

    assert tracker_cfg["_root"] == str(cfg.root)
