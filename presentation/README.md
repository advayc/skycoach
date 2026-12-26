# Demo video

`record.py` records a captioned walkthrough from the real interface. The local
analyzer runs the actual models, and headless Google Chrome drives the same page
the Mac app shows. The video is 1920 × 1080 H.264 at 30 frames per second,
without audio, so you can talk over it.

```bash
.venv/bin/python -m presentation.record             # record, then assemble
.venv/bin/python -m presentation.record --assemble  # rebuild from the last take
```

The export is `presentation/exports/skycoach-demo.mp4`. A JSON file beside it
lists the start time of every step, for cueing a talk. Both stay out of Git,
because the footage comes from public replays under their own terms.

## Inputs

- `.cache/media/practice.mp4` and `bridge.mp4`, from
  `.venv/bin/python -m tools.restore --examples`.
- `.cache/extra/capture.mp4` and `test.mp4`, public player-view recordings from
  `tools/player_samples.py`.
- `reports/dashboard.json` for the result card. Rebuild it with
  `.venv/bin/python -m tools.dashboard` after new measurements.

## What it shows

1. The practice replay with its saved analysis.
2. Playback with calls, tiles and the hand reader.
3. Detected troop markers.
4. Timeline jumps.
5. Opponent and Arena panels.
6. Review against the player's actual plays.
7. A tall phone replay.
8. An imported player-view recording with fresh analysis.
9. Scan all at 3× speed, then Review.
10. The deck editor.
11. Mirror iPhone with a test sender.
12. The floating coach beside the mirrored frame.
13. Stop.
14. The Benchmarks screen.

Title, pipeline, results and setup cards frame the walkthrough.

## How it is recorded

- **Frames.** Chrome's screencast stream supplies the frames with their
  timestamps. The assembler holds each frame until the next one, so the video
  keeps real time. Only the Scan all segment is sped up, and its caption says so.
- **Pointer.** The pointer and click rings are drawn afterwards from the logged
  mouse path, so they also show over dialogs.
- **Mirror mode.** A headless browser cannot open iPhone Mirroring. A test
  sender passes public phone frames through the same `receiveNative` calls that
  `native/Capture.swift` makes, at 6 frames per second. The caption says so.
  When the coach floats, the left side shows the frame that was sent.
- **Network.** Requests outside the local analyzer are blocked, and the
  recording fails if the page reports an error.
- **Timing.** Live analysis runs at its real speed on the machine, so other heavy
  processes slow the calls shown in the video.
