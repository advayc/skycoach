# Re-running the headless simulation

This recipe re-runs the level 13 main-deck series, its delayed-coach baseline and
the level 11 mixed-deck series. Nothing connects to a game or a device. Run every
command from the project root, in one shell.

## Requirements

- Apple silicon Mac, macOS 14 or later.
- `python3.11` (arm64) on `PATH`. The reference environment used 3.11.15.
- `git`, `curl` and the Xcode command line tools (`clang`, `swiftc`, `codesign`).
  `tools/setup.sh` also compiles the Core ML bridge and packages the app.
- Network access during setup, for PyPI, GitHub, the model hosts, Gradle, Maven
  and the CRForge asset CDN.

## Setup

### 1. JDK 21

This is the Temurin build used for the reference environment. The checksum
matches the one Adoptium publishes.

```bash
mkdir -p .cache/research/jdk
curl -fSL -o .cache/research/jdk.tar.gz \
  'https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jdk_aarch64_mac_hotspot_21.0.13.1_2.tar.gz'
echo '48067f2b7c958ed104a9d8a5749be7d25220b0a356b4d2d1bcfaab3e16ad0b14  .cache/research/jdk.tar.gz' | shasum -a 256 -c -
tar -xzf .cache/research/jdk.tar.gz -C .cache/research/jdk --strip-components=1

export JAVA_HOME="$PWD/.cache/research/jdk/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"
java -version
```

Export `JAVA_HOME` again in every new shell. `tools/catalog.py` only sets it when
it is unset, so a different JDK already in `JAVA_HOME` would be used.

### 2. Application environment and weights

```bash
bash tools/setup.sh --simulator
```

This creates `.venv`, installs `requirements-train.txt` (which includes
`requirements.txt`) and TowerBench, restores the pinned weights, converts them
and packages the app. `--simulator` also builds the `kylmaro` opponent in
`.cache/kplan-{action,place}.onnx`.

To restore weights again in an existing environment, run it as a module:

```bash
.venv/bin/python -m tools.restore --simulator
```

`python tools/restore.py` does not work: the project packages are not on the
import path, and `tools/numbers.py` shadows a standard library module.

### 3. CRForge

```bash
bash tools/setup_simulator.sh
bash tools/setup_simulator.sh --check
```

Run this after `tools/setup.sh`. It does not install the application
requirements. It checks out the pinned sources, installs them in editable mode,
builds the CRForge environment and builds the data tables.

`--check` needs no network. It checks the two checkout commits, the JDK, the
venv's Python version, the installed environment, the table directory and two
imports. It does not check weights, package versions or table contents.

| Input | Version |
| --- | --- |
| `voonhous/crforge` | `5bcfbf1349887d03c7da6f0b3face06115a0455d` |
| `ofthevalley/towerbench-eval` | `faae63ffd67e909775046df1395c458d971e086b` |
| Simulator data | `17.456.261213` |
| Gradle (downloaded by the wrapper) | 9.9.3 |

`setup.sh` and `setup_simulator.sh` leave these packages unpinned. The reference
environment had:

```bash
.venv/bin/python -m pip install jpype1==1.8.1 gymnasium==1.4.0 pettingzoo==1.28.0
```

Run that line after setup to match them.

### 4. Preflight

```bash
export JAVA_HOME="$PWD/.cache/research/jdk/Contents/Home"
bash tools/setup_simulator.sh --check
.venv/bin/python -m tools.simulate --help
test -f .cache/kplan-action.onnx && test -f .cache/kplan-place.onnx && echo 'opponent ok'
```

For a short end-to-end test (two games), run:

```bash
.venv/bin/python -u -m tools.simulate --levels 13 --modes projection \
  --opponents scripted --pairs 1 --batch 2 --threads 1 --seed 82071 \
  --output .cache/smoke.json
```

## The series

Each command plays 80 games: 20 matchups, two seats, two opponents. Run the
commands one at a time. A command without `--resume` replaces its output file, so
copy any reports you want to keep first. Never run two processes with the same
`--output`.

```bash
mkdir -p reports

# Main deck, level 13
.venv/bin/python -u -m tools.simulate --levels 13 --modes projection \
  --opponents scripted kylmaro --pairs 20 --batch 8 --threads 1 --seed 82071 \
  --output reports/coach-final.json

# Matching baseline
.venv/bin/python -u -m tools.simulate --levels 13 --modes delay \
  --opponents scripted kylmaro --pairs 20 --batch 8 --threads 1 --seed 82071 \
  --output reports/coach-control.json

# Mixed decks, level 11
.venv/bin/python -u -m tools.simulate --levels 11 --mixed --modes projection \
  --opponents scripted kylmaro --pairs 20 --batch 8 --threads 1 --seed 85049 \
  --output reports/coach-final-mixed.json
```

Set every option shown. The tool defaults differ: `--levels 11`,
`--modes sample`, `--seed 43021`, `--batch 4`, `--threads 2`, `--repeat 1`,
`--output reports/public-state.json`, and both opponents.

### Resume

To continue an interrupted run, repeat the same command with `--resume` added.
It keeps complete batches, replays any partial batch and stops with an error if
the stored schedule differs. It starts from zero if the output file is missing.

Resume compares only seed, seat, decks, level, opponent and mode. It does not
detect changes to code, weights, data, packages, `--batch` or `--threads`. Keep
all of these unchanged, or start a new output file.

### Check completeness

```bash
.venv/bin/python - <<'PY'
import json
for name, mode, level in [('coach-final', 'projection', 13),
                          ('coach-control', 'delay', 13),
                          ('coach-final-mixed', 'projection', 11)]:
    rows = json.load(open(f'reports/{name}.json'))
    keys = {(r['seed'], r['seat'], r['opponent']) for r in rows}
    assert len(rows) == len(keys) == 80, (name, len(rows), len(keys))
    assert all(r['mode'] == mode and r['level'] == level for r in rows), name
    bad = [r for r in rows if r['result'] in ('fault', 'unfinished')]
    print(name, '80 games; fault or unfinished:', len(bad))
PY
```

Also look at the `illegal`, `refused` and `not_modelled` fields before comparing
results.

## What the series do

- **Deck assignment.** In the main series the coached side plays `main` against
  each of the 20 reference decks in `data/decks.json`. With `--mixed` it plays
  each reference deck against another reference deck, offset by seven places.
  Each matchup is played from both seats with the same seed.
- **Levels.** At level 13 the `main` deck uses the card levels in
  `data/decks.json` (Electro Wizard 12, the rest 13), and reference decks use 13.
  At level 11 all cards and towers are 11.
- **Opponents.** `scripted` is CRForge's `ScriptedBot`. `kylmaro` samples from
  the Kylmaro Plan C checkpoint using the simulator's full observation.
- **`projection`.** The coached side sees a reduced observation: unit identity,
  team, quantized position and velocity, and HP in steps of 0.2. It moves troops
  0.35 s ahead, considers abilities, and acts 10 ticks (0.5 s) after choosing.
  A chosen card is blanked from the visible hand while it is pending.
- **`delay`.** The earlier recommender with the same 10-tick delay. It sees unit
  HP as 1.0, does no movement projection and never uses abilities.

The action mask is applied after the choice. A play that has become illegal is
dropped and counted in `closed`.

## Limitations

- The baseline is not a single-variable comparison. `projection` and `delay`
  also differ in HP visibility, ability use, pending-card handling and the pause
  after a play (15 ticks against 25).
- The reduced observation is still idealized. Unit identity, team, hand and
  elixir come from the simulator without recognition errors. These games do not
  measure the vision system, a human player or performance in the real game.
- There is no `delay` baseline for the mixed series.
- Seeds fix the schedule, but identical results across machines or package
  versions have not been verified. ONNX and Core ML files are converted locally
  and are not checked against reference hashes.
- Reports record no code, weight or package versions. Record them with the
  results.
- `--check` confirms the table directory exists but hashes none of it. The
  tables are built from files fetched from the asset CDN, so a rebuild depends on
  that CDN still serving them.

## Data drift

Do not replace `17.456.261213` with a newer export under these source pins. An
intentional update must change the CRForge pin (and TowerBench if required), the
table path in `tools/catalog.py`, the version check in
`tools/setup_simulator.sh`, the generated files in `data/` and this document.
