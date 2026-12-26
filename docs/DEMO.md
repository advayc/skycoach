# Demo Skycoach

On an Apple silicon Mac, run the setup with the example replays:

```sh
bash tools/setup.sh --examples
open dist/Skycoach.app
```

For the browser version of the same interface, run `.venv/bin/python -m app.server --browser` from the checkout.

Click **Open demo** from any screen. It loads a TV Royale replay at a defensive play, with the recommendation, placement marker and hand already visible. Play for a few seconds, pick another call from the timeline, then open **Review** to compare recommendations with the cards the player used. The demo uses saved model output for the bottom player. It doesn’t require an iPhone or a game account.

## Record a walkthrough

With Google Chrome, FFmpeg and the development requirements installed:

```sh
.venv/bin/python -m tools.showcase
```

The command saves a captioned, silent H.264 walkthrough and a still under `artifacts/`. The recording shows the app working with the example replay; the third-party footage stays out of Git.

Replay source: [Clash Royale TV Replays](https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays). Skycoach is unofficial and is not endorsed by Supercell. See [Supercell’s Fan Content Policy](https://supercell.com/en/fan-content-policy/).
