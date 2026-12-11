
from traffic import config



def test_root_is_repo_root():
    assert (config.ROOT / "pyproject.toml").exists()
    assert config.SPLIT_CSV == config.ROOT / "experiments" / "split.csv"


def test_cache_dir_default(monkeypatch):
    monkeypatch.delenv("AI_TRAFFIC_CACHE", raising=False)
    monkeypatch.setattr(config, "PATHS_CONFIG", config.ROOT / "configs" / "does-not-exist.yaml")
    assert config.resolve_cache_dir() == config.DEFAULT_CACHE_DIR


def test_cache_dir_env_wins_over_file(monkeypatch, tmp_path):
    cfg = tmp_path / "paths.yaml"
    cfg.write_text("cache_dir: /from/file\n")
    monkeypatch.setattr(config, "PATHS_CONFIG", cfg)
    monkeypatch.setenv("AI_TRAFFIC_CACHE", str(tmp_path / "from-env"))
    assert config.resolve_cache_dir() == tmp_path / "from-env"


def test_cache_dir_file_wins_over_default(monkeypatch, tmp_path):
    cfg = tmp_path / "paths.yaml"
    cfg.write_text("cache_dir: /from/file\n")
    monkeypatch.setattr(config, "PATHS_CONFIG", cfg)
    monkeypatch.delenv("AI_TRAFFIC_CACHE", raising=False)
    assert str(config.resolve_cache_dir()) == "/from/file"
