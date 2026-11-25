# cold

`cold` moves big folders your Mac hasn't touched in a week to a NAS over SSH, and leaves a link behind, so anything that reads them still finds them, just over the network. A folder comes back only when someone runs `cold pull` and says who they are and why it has to be local.

It's one Python file with no dependencies, built for a Mac with a nearly full internal disk and a Synology (or any NAS you can SSH into) on the same network. The usual candidates are archives, logs and downloaded model files: big, read rarely, and either downloadable again or backed up somewhere else.

## How it works

Each child of a configured **root** is one **unit**: a folder or a single file. A unit moves as a whole, only when no file in it has been read or written for `idle_days`, and only if it is at least `min_unit_mb`. One sweep moves at most `max_sweep_gb`, oldest first.

```mermaid
sequenceDiagram
    participant Cold as cold (on the Mac)
    participant Disk as Mac disk
    participant NAS as NAS over SSH
    participant Share as NAS share, mounted on the Mac

    Note over Cold,Share: cold sweep
    Cold->>Disk: find units idle for idle_days and at least min_unit_mb
    Cold->>Disk: hash every file in the unit (SHA-256)
    Cold->>NAS: stream the unit with tar into .cold-partial/
    NAS-->>Cold: hash every file of the copy (SHA-256)
    alt names, sizes and hashes all match
        Cold->>NAS: move the copy into place
        Cold->>Disk: replace the unit with a link into the share
    else any mismatch
        Cold->>NAS: delete the partial copy (the local unit stays)
    end
    Note over Cold,Share: reading a moved unit
    Disk->>Share: the link resolves into the mounted share (nothing comes back)
    Note over Cold,Share: cold pull PATH --by WHO --reason WHY
    Cold->>NAS: hash, then stream the unit back with tar
    Cold->>Disk: verify, then swap the link for the real folder
    Cold->>NAS: delete the NAS copy
```

Hashing restores each file's access time, so verifying a copy doesn't count as using it. A pull counts as a use, so a pulled unit stays local for at least `idle_days`.

### How `cold` knows a file was read

macOS moves a file's access time forward only when it is earlier than the file's last write. Once a file has been read after it was written, later reads leave no trace, so a model loaded every night can look untouched for weeks. Each sweep therefore **arms** every file in a root: it sets the access time one second before the last write, so the next read moves it forward and the next sweep sees it. `state.json` keeps each unit's last use between sweeps. A unit `cold` hasn't seen before whose files were read after their last write gets a full `idle_days` before it can move, because the read on record may not be the latest one.

### Hugging Face caches

A root with `"kind": "huggingface"` is a hub cache whose models share content through links into `blobs/`. Each `models--*` folder is one unit, made of the blobs only that model uses (each blob's `.refs` file lists its models). Those blobs move; the model's own links stay, so loading it follows them through to the share. A blob another model also uses stays local. Pull or pin by the model folder or by any path inside it.

## Requirements

- macOS, with Python 3.8 or newer (the system `/usr/bin/python3` is fine).
- A NAS you can reach with key-based SSH (`ssh <host>` works with no password prompt), with `python3` and `tar` on it. A Synology with SSH turned on and Python installed works.
- The NAS share mounted on the Mac over SMB, so moved units can be read in place.

## Install

```sh
git clone https://github.com/wrgrant/cold-storage.git ~/Code/cold-storage
mkdir -p ~/.local/bin
ln -s ~/Code/cold-storage/cold.py ~/.local/bin/cold   # ~/.local/bin must be on your PATH
python3 ~/Code/cold-storage/test_cold.py              # optional: the tests use a fake NAS in a temp folder
```

## Configure

Settings live in `~/.config/cold/config.json` (pass `--config <file>` to use another):

```json
{
  "ssh_host": "nas",
  "nas_path": "/volume1/share/cold",
  "mount_path": "/Volumes/share/cold",
  "roots": [
    {"path": "Archive/camera-dumps"},
    {"path": "models", "pattern": "*.gguf"},
    {"path": ".ollama/models/blobs", "pattern": "sha256-*"}
  ],
  "idle_days": 7,
  "min_unit_mb": 200,
  "max_sweep_gb": 200,
  "sweep_every_hours": 20
}
```

| Setting | Required | Meaning |
|---|---|---|
| `ssh_host` | yes | What you'd type after `ssh`: a host name or an alias from `~/.ssh/config`. |
| `nas_path` | yes | The folder on the NAS that holds moved units, as the NAS sees it over SSH. |
| `mount_path` | yes | The same folder as the Mac sees it through the mounted share. Links point here. |
| `roots` | yes | Folders under your home folder whose children are units. `pattern` (default `*`) picks which children, one level down (no `/` or `**`). `"kind": "huggingface"` (no `pattern`) makes each model in a hub cache with shared blobs a unit; see Hugging Face caches above. Roots must be real folders, not links, and one root can't be inside another. |
| `idle_days` | no, 7 | A unit moves only when no file in it has been read or written for this many days. |
| `min_unit_mb` | no, 200 | Smaller units stay put. |
| `max_sweep_gb` | no, 200 | The most one sweep moves. |
| `sweep_every_hours` | no, 20 | How often `cold tick` starts a sweep. |

A unit lands at `<nas_path>/<its path under your home folder>` and its link points to `<mount_path>/<the same path>`. For the example above, `~/models/big.gguf` moves to `/volume1/share/cold/models/big.gguf` on the NAS and becomes a link to `/Volumes/share/cold/models/big.gguf`.

`cold` refuses a config file that's missing, isn't valid JSON, misses a required setting, has a setting it doesn't know, or has a value that could move the wrong files (overlapping roots, a relative or `/` path, a pattern that reaches below one level), and says which. A sweep also skips, and reports as an error, any unit reached through a link, inside the mounted share, or holding a unit that already moved.

## Commands

```sh
cold status            # moved units, whether the share is mounted, the last sweep and its errors
cold sweep --dry-run   # what would move now
cold sweep             # run a sweep now
cold pull <path> --by <who> --reason <why>   # bring a unit back (any path inside it works)
cold pin <path> --by <who> --reason <why>    # never move this unit; `cold unpin` takes the same flags
cold tick              # for a scheduler: start a sweep if one is due, and print JSON saying whether a person needs to know
cold stats             # space saved over time, from history.jsonl
cold stats --png FILE  # the same, plus a chart of disk free and GB offloaded (add --dark for a dark background)
```

`--config <file>` works before or after the command. `--by` and `--reason` are required. `cold pull` on a unit that's already local does nothing and succeeds, so a script that needs local disk (say, a server that memory-maps a model) can call it unconditionally before it starts.

To sweep on a schedule, run `cold tick` every 30 minutes from launchd or cron. It starts a background sweep once `sweep_every_hours` have passed, and its JSON has `"fire": true` and a `message` when a sweep had errors or the share isn't mounted while units are moved. Or run `cold sweep` once a day.

### Stats

`cold stats` reads `history.jsonl` and never writes it. It prints disk free at the first line and now (with the peak), how much is offloaded now, how much was moved and brought back in each week (Monday to Sunday), and the units brought back most often. "Brought back" is the drop in the offloaded total that the week's moves don't explain, so it needs nothing but the totals every line carries.

`--png FILE` also draws disk free and GB offloaded over time, 2400 × 1350 pixels, sized for a post. The chart names no units, so it shows no paths. `cold` stays dependency-free: it writes the chart as SVG and converts it with `sips`, which ships with macOS, or with `rsvg-convert` (librsvg) where there is no `sips`. A `FILE` ending in `.svg` skips the conversion and works anywhere. A chart needs at least two history lines.

### When tick fires

- **A sweep had errors.** Read `sweep.log` in the state folder, fix the cause, and run `cold sweep`. A unit that failed to move is still on the Mac, so nothing is lost.
- **The share isn't mounted while units are moved** (at most once a day). Anything that reads a moved unit through its link fails until the share is mounted again; see the SMB caveat below. `cold pull` still works over SSH.

## State

`~/.local/state/cold-storage/` holds:

- `state.json`: moved units, pins and the last sweep.
- `sweep.log`: output of background sweeps.
- `history.jsonl`: one line per sweep, pull, pin and unpin, with who and why for the last three, and disk-free and moved totals on every line. It's the record of space saved over time, and of what really needed to be local.
- `sweep.lock`: serializes sweeps, pulls, pins and `tick`.

## Caveats

- **A moved unit has one copy, on the NAS.** RAID is not a backup. Use roots whose data you can download again, or back the NAS share up somewhere else.
- **Any read resets the idle clock.** Anything that reads the files in a root, such as `rg` or `find -exec` across it, keeps them local for another `idle_days`. Keep broad searches out of your roots.
- **Sweeps change access times.** Arming sets each file's access time just before its last write; anything else that relies on access times in your roots will see that.
- **macOS can't mount an SMB share from the keychain unattended.** Mount it once in Finder (Go → Connect to Server) and add it to Login Items (System Settings → General → Login Items) so it remounts at every login. Until it's mounted, moved units can't be read through their links, though `cold pull` still works over SSH.
- **Reading a moved unit never brings it back.** Only `cold pull` does, so a batch job can read moved data in place over the network.
- **Don't use a plain root whose children link to each other.** A cache that shares files between entries through links breaks when one entry moves. The Hugging Face hub cache has its own kind for this.
- **A moved Hugging Face model needs the share mounted to load.** With the share unmounted its links dangle, and the Hugging Face library may download the model again. Pull it first, or keep the share in Login Items.

## License

MIT
