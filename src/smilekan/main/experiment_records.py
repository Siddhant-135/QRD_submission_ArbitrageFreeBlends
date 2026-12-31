"""Record experiments in the registry and, optionally, beside their artifacts."""
import csv, datetime as dt, hashlib, json, platform, subprocess, sys
try:
    import fcntl          # not available on Windows
except ImportError:
    fcntl = None
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FIELDS = ["time", "name", "commit", "config_hash", "seed", "config", "metrics"]

def _commit():
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "nogit"


def _artifacts(paths):
    out = []
    for value in paths or ():
        path = Path(value)
        if not path.exists() or not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        try:
            shown = str(path.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            shown = str(path.resolve())
        out.append(dict(path=shown, bytes=path.stat().st_size, sha256=digest.hexdigest()))
    return out


def _versions():
    versions = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__)
    for module in ("scipy", "torch", "kan"):
        try:
            package = __import__(module)
            versions[module] = getattr(package, "__version__", "unknown")
        except Exception:
            versions[module] = "unavailable"
    return versions


def log(name, config, metrics, record_path=None, status="completed", artifact_paths=None):
    """Append a registry row and optionally write a JSON record beside outputs."""
    commit = _commit()
    cfg = json.dumps(config, sort_keys=True, default=str)
    path = ROOT / "results/registry.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", newline="") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        if f.tell() == 0:
            w.writeheader()
        w.writerow(dict(time=dt.datetime.now().isoformat(timespec="seconds"), name=name, commit=commit,
                        config_hash=hashlib.sha1(cfg.encode()).hexdigest()[:10], seed=config.get("seed", ""),
                        config=cfg, metrics=json.dumps(metrics, default=float)))
    if record_path is not None:
        record_path = Path(record_path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(time=dt.datetime.now().isoformat(timespec="seconds"), name=name, status=status,
                       commit=commit, config_hash=hashlib.sha1(cfg.encode()).hexdigest()[:10], config=config,
                       command=[sys.executable, *sys.argv], environment=_versions(),
                       artifacts=_artifacts(artifact_paths), metrics=metrics)
        tmp = record_path.with_suffix(record_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
        tmp.replace(record_path)
