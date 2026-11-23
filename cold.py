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
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

HOME = Path.home()
CONFIG_PATH = HOME / ".config/cold/config.json"


@dataclass
class Root:
    path: str  # relative to home; each child matching `pattern` is one unit
    pattern: str = "*"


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
        if not isinstance(r, dict) or set(r) - {"path", "pattern"} or not isinstance(r.get("path"), str) \
                or not isinstance(r.get("pattern", "*"), str):
            raise bad(f'each of roots must be {{"path": "<folder under home>"}} with an optional "pattern"; got {r!r}')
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
        roots.append(Root(folder, pattern))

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


def units(cfg: Config) -> List[Path]:
    found = []
    for root in cfg.roots:
        base = cfg.home / root.path
        if base.is_dir():
            found += sorted(p for p in base.glob(root.pattern)  # one level down only, so units never nest
                            if p.parent == base and p.name not in (".", "..") and not p.name.startswith(".cold-"))
    return found


def usage(path: Path):
    """(bytes, last use) of a unit: last use is the newest read or write of any file in it."""
    total, last, seen = 0, None, False
    files = [path] if path.is_file() else (Path(d) / f for d, _, fs in os.walk(path) for f in fs)
    for f in files:
        st = os.lstat(f)
        if not f.is_symlink():
            seen = True
            total += st.st_size
            last = max(last or 0, st.st_atime, st.st_mtime)
    return (total, last) if seen else (0, None)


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


def offload(cfg: Config, unit: Path, state: dict) -> None:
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
                           "files": len(local), "at": time.time()}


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
    state["units"][rel] = {"state": "local", "pulled_at": time.time()}


def record(cfg: Config, state: dict, event: str, **fields) -> None:
    """Append one line to history.jsonl: the event plus disk and offload totals, for stats over time."""
    disk = shutil.disk_usage(cfg.home)
    off = [u for u in state["units"].values() if u["state"] == "offloaded"]
    line = {"at": time.time(), "event": event, **fields, "offloaded_units": len(off),
            "offloaded_bytes": sum(u["bytes"] for u in off), "disk_free_bytes": disk.free, "disk_total_bytes": disk.total}
    with open(cfg.state_dir / "history.jsonl", "a") as fh:
        fh.write(json.dumps(line) + "\n")


def unit_for(cfg: Config, path: Path) -> str:
    path = Path(os.path.abspath(path))  # keep the link itself; don't resolve into the share
    for root in cfg.roots:
        base = cfg.home / root.path
        if base in path.parents:
            return rel_of(cfg, base / path.relative_to(base).parts[0])
    raise ColdError(f"{path} is not under a cold-storage root")


# ---- commands --------------------------------------------------------------

def sweep(cfg: Config, dry_run: bool = False) -> dict:
    report = {"at": time.time(), "moved": [], "errors": [], "bytes": 0, "reported": False}
    with locked(cfg) as _:
        state = load_state(cfg)
        cutoff = time.time() - cfg.idle_days * 86400
        candidates = []
        for unit in units(cfg):
            rel = rel_of(cfg, unit)
            if unit.is_symlink() or rel in state["pins"]:
                continue
            size, last = usage(unit)
            if last is not None and last < cutoff and size >= cfg.min_unit_bytes:
                candidates.append((last, size, unit))
        for last, size, unit in sorted(candidates, key=lambda c: c[0]):
            rel = rel_of(cfg, unit)
            if report["bytes"] + size > cfg.max_sweep_bytes:
                continue
            why = unsafe(cfg, unit)  # checked here, not when listing, because an earlier move can make it unsafe
            if why:
                log(f"SKIPPED {rel}: {why}; check that no root is inside another")
                report["errors"].append(f"{rel}: skipped, {why}")
                continue
            if dry_run:
                report["bytes"] += size
                log(f"would move {rel} ({size / 2**30:.1f} GB, last used {time.strftime('%Y-%m-%d', time.localtime(last))})")
                report["moved"].append(rel)
                continue
            try:
                log(f"moving {rel} ({size / 2**30:.1f} GB)")
                offload(cfg, unit, state)
                report["moved"].append(rel)
                report["bytes"] += size
            except (ColdError, OSError, subprocess.CalledProcessError) as e:
                log(f"FAILED {rel}: {e}")
                report["errors"].append(f"{rel}: {e}")
            save_state(cfg, state)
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
    rel = unit_for(cfg, path)
    with locked(cfg):
        state = load_state(cfg)
        u = state["units"].get(rel, {})
        if u.get("state") != "offloaded":
            return rel  # already on this Mac: job scripts call pull unconditionally before they start
        log(f"bringing back {rel} for {by}: {reason}")
        start = time.time()
        pull_unit(cfg, rel, state)
        save_state(cfg, state)
        record(cfg, state, "pull", unit=rel, by=by, reason=reason, bytes=u.get("bytes"),
               seconds=round(time.time() - start, 1))
    return rel


def pin(cfg: Config, path: Path, by: str, reason: str, on: bool = True) -> str:
    require_why(by, reason)
    rel = unit_for(cfg, path)
    with locked(cfg):
        state = load_state(cfg)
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
    for rel, u in sorted(off.items()):
        print(f"  {u['bytes'] / 2**30:7.1f} GB  {time.strftime('%Y-%m-%d', time.localtime(u['at']))}  ~/{rel}")
    if state["pins"]:
        print("Pinned (never moved): " + ", ".join(state["pins"]))
    last = state.get("last_sweep")
    if last:
        print(f"Last sweep {time.strftime('%Y-%m-%d %H:%M', time.localtime(last['at']))}: moved {len(last['moved'])}, "
              f"errors {len(last['errors'])}")
        for e in last["errors"]:
            print(f"  ! {e}")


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
    except ColdError as e:
        print(f"cold: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
