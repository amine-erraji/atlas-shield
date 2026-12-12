import argparse

import pytest

from atlas_shield.cli import parse_with_config


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--mode", default="random")
    return p


def test_config_sets_defaults_and_flags_win(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("C: 0.1\nmode: leave_one_out\n")
    args = parse_with_config(make_parser(), ["--config", str(cfg), "--mode", "random"])
    assert args.C == 0.1 and args.mode == "random"


def test_unknown_config_key_fails(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("learning_rate: 3\n")
    with pytest.raises(SystemExit):
        parse_with_config(make_parser(), ["--config", str(cfg)])
