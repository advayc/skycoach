# Re-running the headless simulation

This recipe re-runs the level 13 main-deck series, its delayed-coach baseline and
the level 11 mixed-deck series. Nothing connects to a game or a device. Run every
command from the project root, in one shell.

## Requirements

- Apple silicon Mac, macOS 14 or later.
- `python3.11` (arm64), `git` and `curl` on `PATH`. The reference environment used
  Python 3.11.15. Xcode tools are not needed for the simulation.
- Network access during setup, for Adoptium (JDK), PyPI, GitHub (sources and the
  policy checkpoints), Gradle, Maven and the CRForge asset CDN. `tools.catalog`
  also fetches a pinned card list from Hugging Face, but the series do not need it.

## Setup

```bash
bash tools/setup_simulator.sh
bash tools/setup_simulator.sh --check
```

The setup script runs these steps and stops at the first failure:

1. Downloads Temurin JDK 21.0.13.1+2 into `.cache/research/jdk` and checks the
   SHA-256 that Adoptium publishes.
2. Clones `voonhous/crforge` and `ofthevalley/towerbench-eval` at the pinned commits.
3. Creates `.venv` if needed and installs `requirements-sim.txt`, then installs the
   two checkouts without changing those pins.
4. Builds the CRForge environment and the `17.456.261213` data tables with Gradle.
5. Runs `.venv/bin/python -m tools.restore --sim-only`, which downloads and checks
   both policy checkpoints and converts them to `models/planc-*.onnx` (coach) and
   `.cache/kplan-*.onnx` (the `kylmaro` opponent).

`--check` needs no network. It checks both checkout commits, the exact JDK build,
arm64 Python 3.11, the CRForge install, that the four policy files exist, every
version pinned in `requirements-sim.txt`, and a SHA-256 digest of the generated
table directory. It warns when `JAVA_HOME` points somewhere else. Setup stops early
if an existing `.venv` uses another Python version or architecture, or if an existing
`.cache/research/jdk` is a different JDK build.

| Input | Version |
| --- | --- |
| `voonhous/crforge` | `5bcfbf1349887d03c7da6f0b3face06115a0455d` |
| `ofthevalley/towerbench-eval` | `faae63ffd67e909775046df1395c458d971e086b` |
| Simulator data | `17.456.261213`, digest `35c4b411bcf0…` |
| JDK | Temurin 21.0.13.1+2, aarch64 |
| Gradle (downloaded by the wrapper) | 9.9.3 |

`tools/catalog.py` regenerates `data/cards.json` and `data/decks.json` from the
same tables and a pinned card list. The series do not need it, because `data/`
already holds the generated files.

The simulator uses `.cache/research/jdk` when `JAVA_HOME` is unset. An existing
`JAVA_HOME` takes precedence, so select the pinned JDK explicitly in any shell
that has one:

```bash
export JAVA_HOME="$PWD/.cache/research/jdk/Contents/Home"
```

To restore the weights again in an existing environment, run it as a module:

```bash
.venv/bin/python -m tools.restore --sim-only
```

`python tools/restore.py` does not work: the project packages are not on the
import path, and `tools/numbers.py` shadows a standard library module.

### Smoke test

Two games, about five seconds on an idle M3 and longer under load:

```bash
.venv/bin/python -u -m tools.simulate --levels 13 --modes projection \
  --opponents scripted --pairs 1 --batch 2 --threads 1 --seed 82071 \
  --output .cache/smoke.json
```

## The series

Each command plays 80 games: 20 matchups, two seats, two opponents. A command
without `--resume` replaces its output file and its provenance record, so copy any
reports you want to keep first. Never run two processes with the same `--output`.
The three series are independent and can run at the same time in separate
processes. A game's result depends on its seed and the settings, including
`--batch` and `--threads`, not on other processes.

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

### Provenance

Each report gets a record beside it, for example `reports/coach-final.meta.json`.
It holds the settings (every option except `--output` and `--resume`) and SHA-256
digests of the project modules the process imported, the policy and forecast
models, the `data/` files, the CRForge tables, install and Python package, and the
installed TowerBench package. The opponent policy is included when `kylmaro` is
one of the opponents. The record also holds package versions, the Python and Java
versions, the machine type, both source commits, this repository's commit and
whether tracked files outside `reports/` had local changes, the start and
finish times and the elapsed seconds. Modules imported during a run are added after
each batch. A fresh run replaces an existing record only when it writes its first
game.

### Resume

To continue an interrupted run, repeat the same command with `--resume` added.
It keeps complete batches and replays any partial batch. It stops with an error if
the stored schedule differs, if the provenance record is missing, or if any
setting, input, package, Python or Java version or machine type differs from the
record. Code files are compared too, including modules the earlier process imported
later in its run, which must still match on disk. The record keeps the repository
state of the first segment and adds one entry per resume. Resuming a finished run
does nothing. It starts from zero if the output file is missing.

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
    meta = json.load(open(f'reports/{name}.meta.json'))
    assert meta['complete'] == meta['games'] == 80 and meta.get('finished'), name
    print(name, '80 games; fault or unfinished:', len(bad), '; commit',
          meta['git']['commit'][:7], 'with local changes' if meta['git']['dirty'] else '')
PY
```

To compare the code behind two reports, diff the `code` and `inputs` fields of
their `.meta.json` files.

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
  versions have not been verified. Each report records the digests of the
  converted policy files, but no reference digest is published for them.
- The tables are built from files fetched from the asset CDN, so a rebuild
  depends on that CDN still serving them. `--check` detects a different build.

## Data drift

Do not replace `17.456.261213` with a newer export under these source pins. An
intentional update must change the CRForge pin (and TowerBench if required), the
table path in `tools/catalog.py`, the version check in
`tools/setup_simulator.sh`, the generated files in `data/` and this document.
