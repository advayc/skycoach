# Skycoach

Skycoach is a real-time Clash Royale coach for Apple silicon Macs. It watches the
iPhone Mirroring window or a recording and reads the hand, next card, elixir,
clock, troops and tower health. It tracks both decks and suggests the next card,
the tile and a short reason, on screen and optionally by voice. It never sends
taps or other input to the game. Frames are analyzed in memory on the Mac and
discarded.

Recognition, response time and decisions have been measured on public replays
and in a headless simulator. A live iPhone Mirroring session and win rates in
real matches have not been tested yet.

A captioned walkthrough can be recorded from the app with
`.venv/bin/python -m presentation.record` (see [presentation/](presentation/README.md)).

## Run it

You need macOS 14 or later on Apple silicon, Python 3.11, the Xcode command line
tools and FFmpeg.

```bash
bash tools/setup.sh --examples --adapt
open dist/Skycoach.app
```

`tools/setup.sh` creates `.venv`, installs the pinned packages, downloads and
checks the third-party weights, converts them for Core ML and packages
`dist/Skycoach.app`. `--examples` prepares two public practice replays.
`--adapt` adds a 1.45 GB download and a local fine-tuning run of 2,400 steps for
the third field detector. The unit results below use it. Third-party weights and
footage are restored locally and are not part of this repository.

For development, `.venv/bin/python -m app.server --browser` opens the same
interface in a browser. Mirror mode needs the Mac app.

## Use it

- **Mirror iPhone.** Start iPhone Mirroring, click **Mirror iPhone**, then
  **Choose window** and pick the iPhone Mirroring window. Skycoach reads up to 12
  frames per second. **Float** keeps a compact panel with the call, hand and
  controls above other windows. **Voice** speaks short cues. **Stop** ends
  capture.
- **Recordings.** **Import recording** or drop a file. Playback is analyzed as it
  plays. **Scan all** builds a timeline for the whole file at four frames per
  second. **Review** compares the last suggestion before each detected play with
  the card the player used. The timeline exports as CSV.
- **Deck.** The default is P.E.K.K.A Bridge Spam: Evo P.E.K.K.A, Hero Electro
  Wizard, Golden Knight, Royal Ghost, Minions, Bandit, Fireball and Zap. Any of
  the 124 cards can replace a slot, with evolution and hero forms per slot. The
  deck can also be read from a deck screenshot or detected from footage.
- **Benchmarks.** Every measurement below, with its sources and limits.
  **Export results** saves them as CSV.

Space plays or pauses, the arrow keys jump five seconds and the period key steps
to the next observation.

## How it works

| Stage | What runs | Code |
| --- | --- | --- |
| Capture | ScreenCaptureKit captures one window chosen in the system picker, encodes sRGB JPEG and drops frames while paused. | `native/Capture.swift` |
| Transport | A loopback-only Starlette server on `127.0.0.1` takes frames over a WebSocket. The page drops late replies so advice never queues up. | `app/server.py`, `web/` |
| Hand and HUD | Classifiers and digit readers for the four cards, the next card, elixir, the clock and overtime. | `app/hud.py`, `app/digits.py` |
| Field | Three YOLO detectors (two public checkpoints and one fine-tuned locally) plus team, unit, health-bar and King Tower readers. Detections are checked against the cards each side has revealed. | `app/arena.py`, `app/fusion.py`, `app/king.py` |
| Match state | Both decks, the card cycle, elixir spent and recent plays. | `app/state.py` |
| Forecasts | Likely hidden cards, the opponent's next card and common replies, trained on 156,160 public replays. | `app/anticipation.py`, `app/turns.py`, `app/replies.py` |
| Decision | The public Plan C policy, exported to ONNX and split into card and placement heads. The coach projects troop movement by 0.35 s, uses health estimates and ability cues, and drops any call the visible hand, elixir or placement rules don't allow. | `app/policy.py`, `app/tactics.py`, `app/advice.py` |
| App | A Swift WKWebView shell that starts the analyzer, speaks cues and stops the analyzer on quit. | `native/Skycoach.swift` |

All training ran on an M3 MacBook Air. No cloud compute was needed. The training
scripts are `tools/train_*.py`.

## Benchmarks

The Benchmarks screen reads `reports/dashboard.json`, which
`.venv/bin/python -m tools.dashboard` builds from the files in `reports/`.

### Recognition

| Test | Result |
| --- | --- |
| Hand slots, 84 fresh player-view frames from three public sources | 333 / 335 (99.4%) |
| Match clock and readable elixir, same frames | 84 / 84 and 80 / 81 |
| Hand slots, 73 TV Royale previews | 289 / 292 (99.0%) |
| Hand slots, three tall phone replays | 189 / 192 (98.4%) |
| Whole eight-card decks over a match, 18 held-out replays covering 122 cards | 36 / 36 |
| Unit and side, 54 labeled frames from the same 18 replays | 98 / 153 (64.1%); the base detector alone found 62 |
| Older battlefield labels, 1,319 frames | 89.3% precision, 85.7% recall |
| Health bars located | 1,273 / 1,288 |

Moving troops are the weakest reading. Check the marked tile before acting on a
call.

### Forecasts

Held out by match from 156,160 public replays.

| Task | Model | Baseline |
| --- | --- | --- |
| Opponent's next card, first guess (1,028,779 plays) | 43.1% (84.3% in the top three) | 30.0% repeating the cycle |
| Reply within four seconds (664,671 replies) | 50.8% | 20.3% most frequent reply |
| A hidden deck card after four reveals (31,509 decks) | 88.3% | 16.8% most popular unseen card |

### Response time

Measured on an Apple M3 with Core ML: 480 frames from two replays at
12 frames per second of media time, after 32 warmup frames. The timer runs from
JPEG encoding to the parsed reply, through the real WebSocket, reader, tracker and
coach. Screen capture, video decoding, drawing and speech are outside it.

| Stage | Median | 95th percentile |
| --- | --- | --- |
| JPEG encoding | 1.3 ms | 1.5 ms |
| Decoding in the analyzer | 1.7 ms | 1.7 ms |
| Hand, elixir and clock | 1.4 ms | 1.5 ms |
| Field: three detectors and the unit readers | 12.1 ms | 15.0 ms |
| Decision (runs only when a call is due) | 0.1 ms | 6.7 ms |
| **Frame to call** | **17.7 ms** | **24.1 ms** |

The slowest frame took 29.8 ms. On the same base detector, Core ML took
3.3 ms at the median against 50.6 ms on the CPU.

### Simulated matches

[CRForge](https://github.com/voonhous/crforge) plays full matches headlessly.
The coach gets simplified observations four times per second: unit identity,
side, quantized position and velocity and health in steps of 0.2. Every play
waits 0.5 s before it reaches the simulator. Each of the 20 matchups is played
from both seats. Screen reading is not involved, so these numbers measure
decisions only.

| Series | vs. Scripted | vs. Kylmaro |
| --- | --- | --- |
| P.E.K.K.A Bridge Spam at the default deck's card levels, coach | 39 / 40 | 14 / 40 |
| Same matchups, baseline | 36 / 40 | 1 / 40 |
| 20 other decks at level 11, coach | 39 / 40 | 4 / 40 |

Against Kylmaro the coach won 13 of the paired games the baseline lost and lost
0 that it won, a change of +32.5 percentage points (95% interval +17.5
to +50.0). Against the scripted bot the change was +7.5 points
(-2.5 to +20.0), so that direction is uncertain. The coach still loses
most games to Kylmaro, and with the other decks it won 4 of 40. In a reference run
with the same deck at level 11, full simulator observations, legal-action masks and
no delay, the underlying policy won 40 of 80 against Kylmaro. Across the 160 coach games, 4,130 plays
reached the simulator. The final check dropped 377 calls that were no longer legal 0.5 s later, and the
engine logged 0 illegal actions and 0 faults.

`Scripted` is CRForge's rule-based bot. `Kylmaro` is a learned policy that sees
the full simulator state. The baseline is the earlier recommender with the same
delay; it also treated every unit as full health, did not project movement and
never used abilities. Every report has a provenance record with the code, model
and simulator digests, and a rerun at the same commit reproduced all 240 games
exactly. [docs/SIMULATION.md](docs/SIMULATION.md) has the setup and commands.

### Compared with GPT Skydive

No matched test against Skydive was possible, so these results cannot show a
100× speedup. To compare, time both tools from the moment a frame appears to the
moment the advice is shown, on the same recordings.

## Repository

| Path | Contents |
| --- | --- |
| `app/` | Analyzer: readers, tracker, forecasts, coach and local server |
| `web/` | Interface |
| `native/` | Swift app shell and window capture |
| `models/` | Models trained for this project (ONNX and Core ML) |
| `data/` | Card catalog, decks and placement masks |
| `tools/` | Setup, training, scoring, simulation and packaging |
| `reports/` | Benchmark results behind the Benchmarks screen |
| `tests/` | Python and JavaScript tests |
| `presentation/` | Demo video recorder |
| `docs/` | Simulation guide |

Tests: `.venv/bin/python -m pytest -q tests`, `node --test tests/*.mjs` and
`.venv/bin/python -m tools.ui_test` for the browser integration test.

## Fair play

Use coaching only where it is allowed. Supercell can penalize third-party
assistance that gives an unfair advantage in competitive matches. See
[Supercell's safe and fair play rules](https://supercell.com/en/safe-and-fair-play/).
This material is unofficial and is not endorsed by Supercell. See Supercell's
[Fan Content Policy](https://supercell.com/en/fan-content-policy/).

## Credits

- Decision policy: [Plan C](https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need),
  under its own license in [licenses/Plan-C.txt](licenses/Plan-C.txt), through
  [TowerBench](https://github.com/ofthevalley/towerbench-eval) (MIT). Opponent
  policy: [Kylmaro](https://github.com/kylmaroclash/kylmaro-ai) (MIT).
- Simulator: [CRForge](https://github.com/voonhous/crforge) (Apache 2.0).
- Field detector: [SudhishNeel/clash-royale-detector](https://huggingface.co/SudhishNeel/clash-royale-detector).
- Data: [KataCR detection dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) (MIT),
  [TV Royale replays](https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays) (MIT),
  [AlphaClash replays](https://huggingface.co/datasets/josefbednar/alphaclash-replays),
  [IL_Replay_1115](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115),
  [cr-bot clips](https://github.com/Keschler/cr-bot),
  [Clash-Quant frames](https://github.com/rohin19/Clash-Quant),
  [claude-royale strategy labels](https://github.com/houseworthe/claude-royale) (MIT) and
  [Clash-Royale-Cards-Data](https://huggingface.co/datasets/WYINGE/Clash-Royale-Cards-Data)
  (CC BY-NC-SA 4.0). Several of these have no stated license or a custom one, so
  their files stay out of this repository.
- Fonts: Inter and Barlow Semi Condensed (SIL Open Font License).

License texts are in [licenses/](licenses/).
