#!/usr/bin/env python3
"""cold: move folders this Mac hasn't read in a week to a NAS, and bring them back.

A unit (one child of a configured root: a drive route, a model file) moves only
after its NAS copy matches file-for-file by SHA-256. Its local path then becomes
a link into the mounted share, so jobs read it in place over the LAN. Only
`cold pull --by <who> --reason <why>` brings it back as a real folder; every
pull and pin is logged with who and why, so what you actually need local builds
up as data.

Settings: ~/.config/cold/config.json (see README.md). Tests: test_cold.py next to this file.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

HOME = Path.home()
CONFIG_PATH = HOME / ".config/cold/config.json"


KINDS = ("folders", "huggingface")


@dataclass
class Root:
    path: str  # relative to home
    pattern: str = "*"  # kind "folders": each child matching `pattern` is one unit
    kind: str = "folders"  # "huggingface": each models--* is one unit, made of the shared blobs only it uses


@dataclass
class Config:
    """Every setting. load_config fills it from config.json; the defaults here are the documented ones."""
    home: Path = HOME
    roots: List[Root] = field(default_factory=list)
    idle_days: float = 7
    min_unit_bytes: int = 200 * 2**20
    max_sweep_bytes: int = 200 * 2**30
    remote_base: str = ""  # the cold folder as the NAS sees it, over SSH
    mount_base: str = ""  # the same folder as this Mac sees it, through the mounted share
    transport: List[str] = field(default_factory=lambda: ["ssh", "nas"])
    state_dir: Path = HOME / ".local/state/cold-storage"
    sweep_every_hours: float = 20
    source: Optional[Path] = None  # the config file this came from, passed on to background sweeps


class ColdError(Exception):
    pass


REQUIRED = ("ssh_host", "nas_path", "mount_path", "roots")
OPTIONAL = ("idle_days", "min_unit_mb", "max_sweep_gb", "sweep_every_hours")


def load_config(path: Path) -> Config:
    """Read config.json, refusing a missing, malformed or misspelled one with a message that says what to fix."""
    def bad(problem: str) -> ColdError:
        return ColdError(f"{path}: {problem}")

    try:
        raw = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise ColdError(f"no config file at {path}; create it as the README's Configure section shows") from None
    except json.JSONDecodeError as e:
        raise bad(f"not valid JSON ({e.msg} at line {e.lineno}, column {e.colno})") from None
    if not isinstance(raw, dict):
        raise bad("must hold one JSON object of settings")
    unknown = sorted(set(raw) - set(REQUIRED + OPTIONAL))
    if unknown:
        raise bad(f"unknown setting {', '.join(unknown)}; the settings are {', '.join(REQUIRED + OPTIONAL)}")
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise bad(f"missing {', '.join(missing)}")

    def text(key: str) -> str:
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise bad(f"{key} must be a non-empty string")
        return raw[key]

    def absolute(key: str, value: str, example: str) -> str:
        if not value.startswith("/") or not value.strip("/"):
            raise bad(f"{key} must be an absolute path below /, like {example}")
        return value.rstrip("/")

    def number(key: str, default: float, scale: int = 1) -> float:
        value = raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value * scale) \
                or value <= 0:
            raise bad(f"{key} must be a finite number above 0")
        return value * scale

    host = text("ssh_host")
    if host.startswith("-") or any(c.isspace() for c in host):
        raise bad("ssh_host must be one host name or ~/.ssh/config alias, with no spaces and no leading -")
    if text("nas_path").startswith("~"):
        raise bad("nas_path is read on the NAS, where ~ isn't expanded; give the absolute path, like /volume1/share/cold")

    if not isinstance(raw["roots"], list) or not raw["roots"]:
        raise bad('roots must be a non-empty list like [{"path": "Archive"}, {"path": "models", "pattern": "*.gguf"}]')
    roots: List[Root] = []
    for r in raw["roots"]:
        if not isinstance(r, dict) or set(r) - {"path", "pattern", "kind"} or not isinstance(r.get("path"), str) \
                or not isinstance(r.get("pattern", "*"), str):
            raise bad(f'each of roots must be {{"path": "<folder under home>"}} with an optional "pattern" or '
                      f'"kind"; got {r!r}')
        kind = r.get("kind", "folders")
        if kind not in KINDS:
            raise bad(f"roots kind {kind!r} for {r['path']!r} must be one of {', '.join(KINDS)}")
        if kind == "huggingface" and "pattern" in r:
            raise bad(f"roots {r['path']!r} has kind huggingface, which picks its own units; drop its pattern")
        parts = [x for x in r["path"].split("/") if x]
        if r["path"].startswith(("/", "~")) or not parts or {".", ".."} & set(parts):
            raise bad(f"roots path {r['path']!r} must name a folder under your home folder, like \"Archive\", "
                      "with no . or .. in it")
        folder, pattern = "/".join(parts), r.get("pattern", "*")
        # A unit is one name directly inside its root; a pattern that reaches further would make units overlap.
        if not pattern or "/" in pattern or "**" in pattern or pattern in (".", ".."):
            raise bad(f"roots pattern {pattern!r} for {folder!r} must match names one level down, like \"*.gguf\"")
        for other in roots:
            if folder == other.path or folder.startswith(other.path + "/") or other.path.startswith(folder + "/"):
                raise bad(f"roots {other.path!r} and {folder!r} overlap; one root can't be inside another")
        roots.append(Root(folder, pattern, kind))

    d = Config()
    return Config(
        roots=roots,
        idle_days=number("idle_days", d.idle_days),
        min_unit_bytes=int(number("min_unit_mb", d.min_unit_bytes / 2**20, 2**20)),
        max_sweep_bytes=int(number("max_sweep_gb", d.max_sweep_bytes / 2**30, 2**30)),
        remote_base=absolute("nas_path", text("nas_path"), "/volume1/share/cold"),
        mount_base=absolute("mount_path", str(Path(text("mount_path")).expanduser()), "/Volumes/share/cold"),
        transport=["ssh", host],
        sweep_every_hours=number("sweep_every_hours", d.sweep_every_hours),
        source=Path(path),
    )


# One manifest routine for both ends, so the Mac and the NAS (Python 3.8) hash
# identically. It restores each file's access time, so verifying a pulled copy
# does not count as using it.
MANIFEST_PY = r'''
import hashlib, json, os, sys
parent, name, hashes = sys.argv[1], sys.argv[2], sys.argv[3] == "hash"
out = {}
def add(p):
    st = os.stat(p)
    digest = None
    if hashes:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        digest = h.hexdigest()
        os.utime(p, (st.st_atime, st.st_mtime))
    out[os.path.relpath(p, parent)] = [st.st_size, digest, st.st_atime, st.st_mtime]
top = os.path.join(parent, name)
if os.path.isfile(top):
    add(top)
else:
    for d, _, files in os.walk(top):
        for f in files:
            p = os.path.join(d, f)
            if not os.path.islink(p):
                add(p)
print(json.dumps(out))
'''

q = shlex.quote


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def remote(cfg: Config, command: str) -> str:
    r = subprocess.run(cfg.transport + [command], capture_output=True, text=True)
    if r.returncode:
        raise ColdError(f"NAS command failed ({r.returncode}): {r.stderr.strip()[:300]}")
    return r.stdout


def manifest(cfg: Config, parent: str, name: str, on_nas: bool, hashes: bool = True) -> Dict[str, list]:
    args = f"{q(parent)} {q(name)} {'hash' if hashes else 'stat'}"
    if on_nas:
        return json.loads(remote(cfg, f"python3 -c {q(MANIFEST_PY)} {args}"))
    r = subprocess.run([sys.executable, "-c", MANIFEST_PY, parent, name, "hash" if hashes else "stat"],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def same_files(a: Dict[str, list], b: Dict[str, list]) -> bool:
    return a.keys() == b.keys() and all(a[k][:2] == b[k][:2] for k in a)


def stream(producer: List[str], consumer: List[str]) -> None:
    """Pipe one tar into another and fail unless both ends succeed."""
    env = dict(os.environ, COPYFILE_DISABLE="1")
    src = subprocess.Popen(producer, stdout=subprocess.PIPE, env=env)
    dst = subprocess.run(consumer, stdin=src.stdout, capture_output=True, text=True, env=env)
    src.stdout.close()
    if src.wait() or dst.returncode:
        raise ColdError(f"copy failed: {dst.stderr.strip()[:300]}")


# ---- state ---------------------------------------------------------------

def load_state(cfg: Config) -> dict:
    try:
        return json.loads((cfg.state_dir / "state.json").read_text())
    except FileNotFoundError:
        return {"units": {}, "pins": [], "last_sweep": None}


def save_state(cfg: Config, state: dict) -> None:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    tmp = cfg.state_dir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(cfg.state_dir / "state.json")


@contextmanager
def locked(cfg: Config, wait: bool = True):
    """Every change to units or state happens under this lock."""
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.state_dir / "sweep.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


# ---- units ---------------------------------------------------------------

def rel_of(cfg: Config, path: Path) -> str:
    return str(path.relative_to(cfg.home))


def hf_units(cfg: Config, base: Path) -> List[Tuple[str, List[Path]]]:
    """A Hugging Face cache with shared blobs: each models--* is a unit made of the blobs only it uses.

    Each blob's .refs file lists the models that point at it. A blob another model also uses stays local,
    and a blob that already moved is a link, so it isn't listed again."""
    owned: Dict[str, List[Path]] = {}
    for refs in base.glob("blobs/*/*.refs"):
        blob = refs.with_name(refs.name[:-len(".refs")])
        if blob.is_symlink() or not blob.is_file():
            continue
        models = {line.split("/", 1)[0] for line in refs.read_text().split() if line}
        if len(models) == 1:
            owned.setdefault(models.pop(), []).append(blob)
    return [(rel_of(cfg, base / m), sorted(b)) for m, b in sorted(owned.items())
            if m.startswith("models--") and (base / m).is_dir()]


def units(cfg: Config) -> List[Tuple[str, List[Path]]]:
    """Every unit as (name, the paths that move): a folder or file, or a Hugging Face model's own blobs."""
    found = []
    for root in cfg.roots:
        base = cfg.home / root.path
        if not base.is_dir():
            continue
        if root.kind == "huggingface":
            found += hf_units(cfg, base)
            continue
        found += [(rel_of(cfg, p), [p]) for p in sorted(base.glob(root.pattern))  # one level down only
                  if p.parent == base and p.name not in (".", "..") and not p.name.startswith(".cold-")]
    return found


def files_of(members: List[Path]):
    """(path, stat) of every real file in a unit's members; members that already moved are links and skipped."""
    for m in members:
        if m.is_symlink():
            continue
        for f in [m] if m.is_file() else (Path(d) / x for d, _, fs in os.walk(m) for x in fs):
            st = os.lstat(f)
            if not f.is_symlink():
                yield f, st


def last_use(prev: Optional[float], stats, now: float) -> float:
    """When a unit was last read or written.

    macOS moves a file's access time forward only when it isn't already after the last write. Once a
    file has been read after a write, later reads leave no trace until the access time is set back
    (see arm). So when a file was read after its last write and no earlier sweep armed it, that read
    may not be the latest one, and the unit counts as used now: it waits a full idle period."""
    observed = max(max(st.st_atime, st.st_mtime) for st in stats)
    if prev is None and any(st.st_atime_ns > st.st_mtime_ns for st in stats):
        return now
    return max(prev or 0, observed)


def arm(files) -> None:
    """Set access time one second before the last write, so the next read moves it forward and the next
    sweep sees it. Equal to the write time is not enough: macOS then leaves it alone too."""
    for f, st in files:
        if st.st_atime_ns >= st.st_mtime_ns:
            os.utime(f, ns=(max(0, st.st_mtime_ns - 10**9), st.st_mtime_ns), follow_symlinks=False)


def unsafe(cfg: Config, unit: Path) -> Optional[str]:
    """Why moving this unit could lose files, or None. Its files must be reachable by one real path only:
    not through a link above it, not inside the share, and not holding a unit that already moved."""
    for parent in unit.parents:
        if parent == cfg.home:
            break
        if parent.is_symlink():
            return f"~/{rel_of(cfg, parent)} is a link"
    share, real = Path(os.path.realpath(cfg.mount_base)), Path(os.path.realpath(unit))
    if real == share or share in real.parents:
        return "it is inside the mounted share"
    if unit.is_dir():
        for d, dirs, files in os.walk(unit):
            for name in dirs + files:
                if os.path.islink(os.path.join(d, name)) and \
                        os.readlink(os.path.join(d, name)).startswith(cfg.mount_base + "/"):
                    return f"it holds a moved unit ({os.path.join(d, name)})"
    return None


def offload(cfg: Config, unit: Path, state: dict, group: Optional[str] = None) -> None:
    rel = rel_of(cfg, unit)
    rparent = f"{cfg.remote_base}/{Path(rel).parent}"
    partial = f"{rparent}/.cold-partial"
    local = manifest(cfg, str(unit.parent), unit.name, on_nas=False)
    remote(cfg, f"rm -rf {q(partial + '/' + unit.name)} && mkdir -p {q(partial)}")
    stream(["tar", "--no-xattrs", "-cf", "-", "-C", str(unit.parent), unit.name],
           cfg.transport + [f"tar -xf - -C {q(partial)}"])
    if not same_files(local, manifest(cfg, partial, unit.name, on_nas=True)):
        remote(cfg, f"rm -rf {q(partial + '/' + unit.name)}")
        raise ColdError("NAS copy does not match the local files; local copy kept")
    dest = f"{cfg.remote_base}/{rel}"
    remote(cfg, f"rm -rf {q(dest)} && mv {q(partial + '/' + unit.name)} {q(dest)} && (rmdir {q(partial)} 2>/dev/null; true)")
    doomed = unit.with_name(f".cold-removing-{unit.name}")
    os.rename(unit, doomed)
    os.symlink(f"{cfg.mount_base}/{rel}", unit)
    shutil.rmtree(doomed) if doomed.is_dir() else doomed.unlink()
    state["units"][rel] = {"state": "offloaded", "bytes": sum(v[0] for v in local.values()),
                           "files": len(local), "at": time.time(), **({"group": group} if group else {})}


def pull_unit(cfg: Config, rel: str, state: dict) -> None:
    unit = cfg.home / rel
    rparent = f"{cfg.remote_base}/{Path(rel).parent}"
    on_nas = manifest(cfg, rparent, unit.name, on_nas=True)
    tmp = unit.parent / f".cold-pull-{unit.name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        stream(cfg.transport + [f"tar -cf - -C {q(rparent)} {q(unit.name)}"], ["tar", "-xf", "-", "-C", str(tmp)])
        if not same_files(on_nas, manifest(cfg, str(tmp), unit.name, on_nas=False)):
            raise ColdError("pulled copy does not match the NAS; NAS copy kept")
        now = time.time()  # a pull is a use: restart the idle clock
        restored = tmp / unit.name
        for f in [restored] if restored.is_file() else (Path(d) / x for d, _, fs in os.walk(restored) for x in fs):
            os.utime(f, (now, os.stat(f).st_mtime))
        if unit.is_symlink():
            unit.unlink()
        os.rename(restored, unit)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    remote(cfg, f"rm -rf {q(cfg.remote_base + '/' + rel)}")
    group = state["units"].get(rel, {}).get("group")
    state["units"][rel] = {"state": "local", "pulled_at": time.time()}
    state.setdefault("seen", {})[group or rel] = {"last_use": time.time()}


def record(cfg: Config, state: dict, event: str, **fields) -> None:
    """Append one line to history.jsonl: the event plus disk and offload totals, for stats over time."""
    disk = shutil.disk_usage(cfg.home)
    off = [u for u in state["units"].values() if u["state"] == "offloaded"]
    line = {"at": time.time(), "event": event, **fields, "offloaded_units": len(off),
            "offloaded_bytes": sum(u["bytes"] for u in off), "disk_free_bytes": disk.free, "disk_total_bytes": disk.total}
    with open(cfg.state_dir / "history.jsonl", "a") as fh:
        fh.write(json.dumps(line) + "\n")


def unit_for(cfg: Config, path: Path, state: dict) -> str:
    path = Path(os.path.abspath(path))  # keep the link itself; don't resolve into the share
    for root in cfg.roots:
        base = cfg.home / root.path
        if base in path.parents:
            rel = rel_of(cfg, base / path.relative_to(base).parts[0])
            if root.kind == "huggingface" and not path.relative_to(base).parts[0].startswith("models--"):
                rel = state["units"].get(rel_of(cfg, path), {}).get("group")  # a blob: name its model
                if not rel:
                    raise ColdError(f"{path} is not a model's blob that cold moved; name the models--* folder")
            return rel
    raise ColdError(f"{path} is not under a cold-storage root")


def members_of(state: dict, rel: str) -> List[str]:
    """The moved paths that make up a unit: the unit itself, or a Hugging Face model's blobs."""
    return sorted(r for r, u in state["units"].items()
                  if u["state"] == "offloaded" and (r == rel or u.get("group") == rel))


# ---- commands --------------------------------------------------------------

def sweep(cfg: Config, dry_run: bool = False) -> dict:
    report = {"at": time.time(), "moved": [], "errors": [], "bytes": 0, "reported": False}
    with locked(cfg) as _:
        state = load_state(cfg)
        seen = state.setdefault("seen", {})
        now = time.time()
        cutoff = now - cfg.idle_days * 86400
        candidates, listed = [], set()
        for rel, members in units(cfg):
            listed.add(rel)
            if rel in state["pins"]:
                continue
            files = list(files_of(members))
            if not files:
                continue
            last = last_use(seen.get(rel, {}).get("last_use"), [st for _, st in files], now)
            if not dry_run:
                seen[rel] = {"last_use": last}
                arm(files)
            size = sum(st.st_size for _, st in files)
            if last < cutoff and size >= cfg.min_unit_bytes:
                candidates.append((last, size, rel, [m for m in members if not m.is_symlink()]))
        if not dry_run:
            # Forget units that are gone. A moved unit isn't listed, and a pull records its use again.
            state["seen"] = {r: v for r, v in seen.items() if r in listed}
            save_state(cfg, state)
        for last, size, rel, members in sorted(candidates, key=lambda c: c[0]):
            if report["bytes"] + size > cfg.max_sweep_bytes:
                continue
            # checked here, not when listing, because an earlier move can make it unsafe
            why = next(filter(None, (unsafe(cfg, m) for m in members)), None)
            if why:
                log(f"SKIPPED {rel}: {why}; check that no root is inside another")
                report["errors"].append(f"{rel}: skipped, {why}")
                continue
            if dry_run:
                report["bytes"] += size
                log(f"would move {rel} ({size / 2**30:.1f} GB, last used {time.strftime('%Y-%m-%d', time.localtime(last))})")
                report["moved"].append(rel)
                continue
            log(f"moving {rel} ({size / 2**30:.1f} GB)")
            failed = False
            for m in members:
                try:
                    offload(cfg, m, state, group=rel if rel_of(cfg, m) != rel else None)
                except (ColdError, OSError, subprocess.CalledProcessError) as e:
                    log(f"FAILED {rel_of(cfg, m)}: {e}")
                    report["errors"].append(f"{rel_of(cfg, m)}: {e}")
                    failed = True
                save_state(cfg, state)
            if not failed:
                report["moved"].append(rel)
                report["bytes"] += size
        if not dry_run:
            state["last_sweep"] = report
            save_state(cfg, state)
            record(cfg, state, "sweep", moved=report["moved"], moved_bytes=report["bytes"],
                   errors=len(report["errors"]))
    log(f"sweep done: moved {len(report['moved'])} ({report['bytes'] / 2**30:.1f} GB), "
        f"errors {len(report['errors'])}")
    return report


def require_why(by: str, reason: str) -> None:
    """Bringing data back or pinning it is a claim that it must be local; record who claims it and why."""
    if not by.strip() or not reason.strip():
        raise ColdError("say who you are and why (--by <your name, or the job or agent> --reason <what needs it local>)")


def pull(cfg: Config, path: Path, by: str, reason: str) -> str:
    require_why(by, reason)
    with locked(cfg):
        state = load_state(cfg)
        rel = unit_for(cfg, path, state)
        members = members_of(state, rel)
        if not members:
            return rel  # already on this Mac: job scripts call pull unconditionally before they start
        log(f"bringing back {rel} for {by}: {reason}")
        start, moved = time.time(), sum(state["units"][m]["bytes"] for m in members)
        for m in members:
            pull_unit(cfg, m, state)
            save_state(cfg, state)
        record(cfg, state, "pull", unit=rel, by=by, reason=reason, bytes=moved,
               seconds=round(time.time() - start, 1))
    return rel


def pin(cfg: Config, path: Path, by: str, reason: str, on: bool = True) -> str:
    require_why(by, reason)
    with locked(cfg):
        state = load_state(cfg)
        rel = unit_for(cfg, path, state)
        pins = set(state["pins"])
        pins.add(rel) if on else pins.discard(rel)
        state["pins"] = sorted(pins)
        save_state(cfg, state)
        record(cfg, state, "pin" if on else "unpin", unit=rel, by=by, reason=reason)
    return rel


def spawn_sweep(cfg: Config) -> None:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.state_dir / "sweep.log", "a") as out:
        config = ["--config", str(cfg.source)] if cfg.source else []
        subprocess.Popen([sys.executable, os.path.abspath(__file__), *config, "sweep"], stdout=out,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


def tick(cfg: Config, spawn: Callable[[], None] = None) -> dict:
    """A scheduler's gate: start a due sweep in the background; fire only when a person needs to know."""
    spawn = spawn or (lambda: spawn_sweep(cfg))
    with locked(cfg, wait=False) as got:
        if not got:
            return {"fire": False, "reason": "sweep running"}
        state = load_state(cfg)
        notes = []
        last = state.get("last_sweep")
        if last and last["errors"] and not last.get("reported"):
            notes.append("The last cold-storage sweep had errors:\n- " + "\n- ".join(last["errors"]))
            last["reported"] = True
        offloaded = [r for r, u in state["units"].items() if u["state"] == "offloaded"]
        today = time.strftime("%Y-%m-%d")
        if offloaded and not Path(cfg.mount_base).is_dir() and state.get("mount_warned_on") != today:
            notes.append(f"The NAS share isn't mounted, so the {len(offloaded)} offloaded units can't be read "
                         "in place until it is mounted (`cold pull <path>` still works over SSH).")
            state["mount_warned_on"] = today
        save_state(cfg, state)
        due = not last or time.time() - last["at"] >= cfg.sweep_every_hours * 3600
    if due:
        spawn()
    reason = "; ".join(["sweep started"] * due + ["needs attention"] * bool(notes)) or "nothing due"
    out = {"fire": bool(notes), "reason": reason}
    if notes:
        out["message"] = ("Cold storage needs a look (`cold status` shows the state; the README's "
                          "\"When tick fires\" says what to do):\n\n" + "\n\n".join(notes)
                          + f"\n\nState and log: {cfg.state_dir}/.")
    return out


def status(cfg: Config) -> None:
    state = load_state(cfg)
    off = {r: u for r, u in state["units"].items() if u["state"] == "offloaded"}
    print(f"Share mounted: {'yes' if Path(cfg.mount_base).is_dir() else 'NO'} ({cfg.mount_base})")
    print(f"Offloaded: {len(off)} units, {sum(u['bytes'] for u in off.values()) / 2**30:.1f} GB")
    shown: Dict[str, list] = {}
    for rel, u in off.items():
        row = shown.setdefault(u.get("group") or rel, [0, u["at"]])
        row[0] += u["bytes"]
        row[1] = min(row[1], u["at"])
    for rel, (size, at) in sorted(shown.items()):
        print(f"  {size / 2**30:7.1f} GB  {time.strftime('%Y-%m-%d', time.localtime(at))}  ~/{rel}")
    if state["pins"]:
        print("Pinned (never moved): " + ", ".join(state["pins"]))
    last = state.get("last_sweep")
    if last:
        print(f"Last sweep {time.strftime('%Y-%m-%d %H:%M', time.localtime(last['at']))}: moved {len(last['moved'])}, "
              f"errors {len(last['errors'])}")
        for e in last["errors"]:
            print(f"  ! {e}")


# ---- stats ------------------------------------------------------------------
# Read-only views of history.jsonl. Every line carries disk-free and offloaded totals, so a chart or a
# weekly sum needs nothing else.

def gb(n: float) -> str:
    return f"{n / 2**30:.1f} GB"


def load_history(path: Path):
    """(lines in time order, how many unreadable lines were skipped). A line torn by a crash mid-write is skipped."""
    try:
        raw = Path(path).read_text().splitlines()
    except FileNotFoundError:
        return [], 0
    lines, skipped = [], 0
    for text in filter(str.strip, raw):
        try:
            line = json.loads(text)
            float(line["at"]), int(line["disk_free_bytes"]), int(line["offloaded_bytes"])
        except (ValueError, TypeError, KeyError):
            skipped += 1
            continue
        lines.append(line)
    return sorted(lines, key=lambda l: l["at"]), skipped


def brought_back(prev: dict, line: dict) -> int:
    """Bytes brought back between two lines: the drop in the offloaded total that moves don't explain."""
    return max(0, prev["offloaded_bytes"] + line.get("moved_bytes", 0) - line["offloaded_bytes"])


def summarize(lines: List[dict]) -> dict:
    """The numbers `cold stats` prints, from history lines in time order (at least one)."""
    def monday(t: float) -> date:
        d = date.fromtimestamp(t)
        return d - timedelta(days=d.weekday())

    first, last = lines[0], lines[-1]
    weeks = {}
    week = monday(first["at"])
    while week <= monday(last["at"]):  # quiet weeks show as zero rather than vanish
        weeks[week] = [0, 0]
        week += timedelta(days=7)
    pulls: Dict[str, int] = {}
    for prev, line in zip([None] + lines, lines):
        totals = weeks[monday(line["at"])]
        totals[0] += line.get("moved_bytes", 0)
        totals[1] += brought_back(prev, line) if prev else 0
        # Older versions brought units back during a sweep and listed them under "promoted".
        for rel in ([line["unit"]] if line.get("event") == "pull" else []) + line.get("promoted", []):
            pulls[rel] = pulls.get(rel, 0) + 1
    return {
        "first": first,
        "last": last,
        "peak": max(lines, key=lambda l: l["disk_free_bytes"]),
        "weeks": [(w, m, b) for w, (m, b) in weeks.items()],
        "pulled": sorted(pulls.items(), key=lambda kv: (-kv[1], kv[0])),
    }


def stats_report(lines: List[dict], skipped: int = 0, top: int = 5) -> str:
    s = summarize(lines)
    first, last, peak = s["first"], s["last"], s["peak"]
    day = lambda line: time.strftime("%Y-%m-%d", time.localtime(line["at"]))
    change = last["disk_free_bytes"] - first["disk_free_bytes"]
    out = [f"From {len(lines)} history lines, {day(first)} to {day(last)}"
           + (f" ({skipped} unreadable lines skipped)" if skipped else ""), "",
           f"Disk free   {gb(first['disk_free_bytes'])} on {day(first)}, {gb(last['disk_free_bytes'])} now "
           f"({'+' if change >= 0 else '-'}{gb(abs(change))}); peak {gb(peak['disk_free_bytes'])} on {day(peak)}",
           f"Offloaded   {gb(last['offloaded_bytes'])} now, in {last['offloaded_units']} units", "",
           f"{'Week of':<12}{'Moved':>10}{'Brought back':>15}"]
    out += [f"{str(w):<12}{gb(m):>10}{gb(b):>15}" for w, m, b in s["weeks"]]
    out += ["", "Most brought back" if s["pulled"] else "Nothing brought back yet"]
    out += [f"  {n}x  ~/{rel}" for rel, n in s["pulled"][:top]]
    if len(s["pulled"]) > top:
        out.append(f"  and {len(s['pulled']) - top} more")
    return "\n".join(out)


# Colors from a palette checked for color-blind separation and contrast on each surface, light then dark.
THEMES = {
    False: {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
            "axis": "#c3c2b7", "free": "#2a78d6", "off": "#eb6834"},
    True: {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
           "axis": "#383835", "free": "#3987e5", "off": "#d95926"},
}


def nice_step(top: float, ticks: int = 5) -> float:
    """The smallest 1, 2, 2.5 or 5 times a power of ten that covers `top` in at most `ticks` steps."""
    magnitude = 10 ** math.floor(math.log10(max(top, 1) / ticks))
    return next(m * magnitude for m in (1, 2, 2.5, 5, 10, 20) if m * magnitude * ticks >= top)


def chart_svg(lines: List[dict], dark: bool = False) -> str:
    """A 1200x675 chart of disk free and bytes offloaded over time. It names no unit, so it holds no paths."""
    c = THEMES[dark]
    W, H, left, right, top, bottom = 1200, 675, 96, 1010, 190, 605
    t0, t1 = lines[0]["at"], max(lines[-1]["at"], lines[0]["at"] + 1)
    free = [l["disk_free_bytes"] / 2**30 for l in lines]
    off = [l["offloaded_bytes"] / 2**30 for l in lines]
    step = nice_step(max(free + off) * 1.08)
    ymax = step * max(1, math.ceil(max(free + off) * 1.08 / step))  # at least one step, even when all is zero
    x = lambda t: left + (t - t0) / (t1 - t0) * (right - left)
    y = lambda v: bottom - v / ymax * (bottom - top)
    whole = lambda v: f"{v:,.0f} GB" if v >= 10 else f"{v:.1f} GB"
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;")
    font = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"

    def text(px, py, s, size, fill, anchor="start", weight=400):
        return (f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                f'text-anchor="{anchor}">{esc(s)}</text>')

    day = lambda t: time.strftime("%b %-d", time.localtime(t))
    year = time.strftime("%Y", time.localtime(t1))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W * 2}" height="{H * 2}" viewBox="0 0 {W} {H}" '
           f'font-family="{font}">', f'<rect width="{W}" height="{H}" fill="{c["surface"]}"/>',
           text(left, 72, f"Disk free: {whole(free[0])} to {whole(free[-1])}", 38, c["ink"], weight=600),
           text(left, 110, f"Free space on the Mac, and data that cold moved to the NAS, {day(t0)} to {day(t1)} {year}",
                22, c["ink2"])]
    for i, (label, key) in enumerate((("Disk free", "free"), ("Offloaded to the NAS", "off"))):
        lx = left + i * 190
        out.append(f'<line x1="{lx}" y1="146" x2="{lx + 28}" y2="146" stroke="{c[key]}" stroke-width="4" '
                   'stroke-linecap="round"/>')
        out.append(text(lx + 38, 153, label, 20, c["ink2"]))
    v = 0.0
    while v <= ymax + 1e-9:  # hairline grid with the GB ticks beside it
        stroke = c["axis"] if v == 0 else c["grid"]
        out.append(f'<line x1="{left}" y1="{y(v):.1f}" x2="{right}" y2="{y(v):.1f}" stroke="{stroke}" stroke-width="1"/>')
        out.append(text(left - 14, y(v) + 7, f"{v:,.0f}", 18, c["muted"], "end"))
        v += step
    # Day ticks at local midnight, every 1, 2 or 7 days so at most eight fit.
    span_days = (t1 - t0) / 86400
    every = next((d for d in (1, 2, 7, 14, 28) if span_days / d <= 8), 56)
    tick = datetime.combine(date.fromtimestamp(t0), datetime.min.time()).timestamp()
    ticks = []
    while tick <= t1:
        if tick >= t0:
            ticks.append(tick)
        tick = (datetime.fromtimestamp(tick) + timedelta(days=every)).timestamp()
    for t in ticks or [t0]:
        out.append(text(x(t), bottom + 32, day(t), 18, c["muted"], "middle"))
    for key, values in (("off", off), ("free", free)):
        points = " ".join(f"{x(l['at']):.1f},{y(v):.1f}" for l, v in zip(lines, values))
        out.append(f'<polyline points="{points}" fill="none" stroke="{c[key]}" stroke-width="3" '
                   'stroke-linejoin="round" stroke-linecap="round"/>')
    # Selective labels: the title gives the start, so label the peak and where both series end.
    dots = [(lines[0]["at"], free[0], "free"), (lines[-1]["at"], free[-1], "free"), (lines[-1]["at"], off[-1], "off")]
    peak = max(range(len(free)), key=free.__getitem__)
    if 0 < peak < len(free) - 1:
        dots.append((lines[peak]["at"], free[peak], "free"))
        out.append(text(x(lines[peak]["at"]) + 14, y(free[peak]) - 12, f"{whole(free[peak])} at the peak", 20,
                        c["ink"], weight=600))
    end_free, end_off = y(free[-1]), y(off[-1])
    if abs(end_free - end_off) < 26:  # keep the two end labels apart, each on its own side of the gap
        mid, sign = (end_free + end_off) / 2, 1 if end_free >= end_off else -1
        end_free, end_off = mid + 13 * sign, mid - 13 * sign
    out.append(text(right + 16, end_free + 7, f"{whole(free[-1])} free", 20, c["ink"], weight=600))
    out.append(text(right + 16, end_off + 7, f"{whole(off[-1])} offloaded", 20, c["ink"], weight=600))
    for t, v, key in dots:  # end-dots ringed in the surface color so they read where lines cross
        out.append(f'<circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="6" fill="{c[key]}" stroke="{c["surface"]}" '
                   'stroke-width="2.5"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_chart(svg: str, path: Path) -> None:
    """Write `.svg` as is; for `.png`, convert with sips (ships with macOS) or rsvg-convert (librsvg)."""
    path = Path(path)
    if path.suffix.lower() == ".svg":
        path.write_text(svg)
        return
    if path.suffix.lower() != ".png":
        raise ColdError(f"{path}: the chart is written as .png or .svg")
    tools = [["sips", "-s", "format", "png", "{svg}", "--out", "{png}"], ["rsvg-convert", "-o", "{png}", "{svg}"]]
    tool = next((t for t in tools if shutil.which(t[0])), None)
    if not tool:
        raise ColdError("a .png chart needs sips (macOS) or rsvg-convert (librsvg); give a .svg path instead")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "chart.svg"
        src.write_text(svg)
        r = subprocess.run([a.format(svg=src, png=path) for a in tool], capture_output=True, text=True)
        if r.returncode or not path.is_file():
            raise ColdError(f"{tool[0]} could not convert the chart: {(r.stderr or r.stdout).strip()[:300]}")


def stats(cfg: Config, chart: Optional[Path] = None, dark: bool = False) -> str:
    """The stats report; with `chart`, also write the chart there. Reads history.jsonl and never writes it."""
    path = cfg.state_dir / "history.jsonl"
    lines, skipped = load_history(path)
    if chart is not None:
        if len(lines) < 2:
            raise ColdError(f"a chart needs at least two history lines; {path} has {len(lines)}")
        write_chart(chart_svg(lines, dark), chart)
    if not lines:
        return f"cold: no history yet in {path}; every `cold sweep` and `cold pull` adds a line"
    return stats_report(lines, skipped)


def main(argv: List[str] = None) -> int:
    # --config works before or after the command: each parser sets it only when it is given.
    config = argparse.ArgumentParser(add_help=False)
    config.add_argument("--config", type=Path, default=argparse.SUPPRESS, help=f"settings file (default {CONFIG_PATH})")
    p = argparse.ArgumentParser(prog="cold", description=__doc__.split("\n")[0], parents=[config])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", parents=[config])
    s = sub.add_parser("sweep", parents=[config])
    s.add_argument("--dry-run", action="store_true")
    for name in ("pull", "pin", "unpin"):
        c = sub.add_parser(name, parents=[config])
        c.add_argument("path", type=Path)
        c.add_argument("--by", required=True, help="who: your name, or the job or agent asking")
        c.add_argument("--reason", required=True, help="what needs it local, in a few words")
    sub.add_parser("tick", parents=[config])
    st = sub.add_parser("stats", parents=[config], help="space saved over time, from history.jsonl")
    st.add_argument("--png", type=Path, metavar="FILE", help="also write a chart of disk free and GB offloaded "
                    "(.png needs sips or rsvg-convert; .svg needs nothing)")
    st.add_argument("--dark", action="store_true", help="draw the chart on a dark background")
    a = p.parse_args(argv)
    try:
        cfg = load_config(getattr(a, "config", CONFIG_PATH))
        if a.cmd == "status":
            status(cfg)
        elif a.cmd == "sweep":
            return 1 if sweep(cfg, a.dry_run)["errors"] else 0
        elif a.cmd == "pull":
            print(f"back on this Mac: ~/{pull(cfg, a.path, a.by, a.reason)}")
        elif a.cmd in ("pin", "unpin"):
            print(f"{a.cmd}ned: ~/{pin(cfg, a.path, a.by, a.reason, a.cmd == 'pin')}")
        elif a.cmd == "tick":
            print(json.dumps(tick(cfg)))
        elif a.cmd == "stats":
            print(stats(cfg, a.png, a.dark))
            if a.png:
                print(f"chart: {a.png}")
    except ColdError as e:
        print(f"cold: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
