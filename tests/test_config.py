from __future__ import annotations

from catscram.config import parse_config


def test_parse_config_resolves_relative_paths(tmp_path):
    config = parse_config(
        {
            "model": {"path": "models/model.rknn"},
            "detection": {"debug_frame_dir": "frames"},
            "gpio": {"dry_run": True, "line": 7},
            "web": {"port": 9090},
        },
        base_dir=tmp_path,
    )

    assert config.model.path == tmp_path / "models/model.rknn"
    assert config.detection.debug_frame_dir == tmp_path / "frames"
    assert config.gpio.dry_run is True
    assert config.gpio.line == 7
    assert config.web.port == 9090
