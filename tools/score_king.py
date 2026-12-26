"""Score app.king on development samples only. See tests/king-dev.txt.

Positives come from the labeled phone TV samples. Every king in the TV Royale
frames87 strip is inactive, so a sparse sample of it counts false positives only.
Usage: .venv/bin/python -m tools.score_king [--step N]
"""
import argparse
import json
import time
import cv2
from app import ROOT, king
from app.digits import Digits
from app.hud import Hud, portrait, layout
from app.detector import W, H


def labels():
    for line in (ROOT / 'tests/king-dev.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        match, row, foe, own = line.split()
        yield match, int(row), None if foe == '-' else int(foe), None if own == '-' else int(own)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, default=25, help='frames87 sampling stride')
    args = parser.parse_args()
    digits, hud = Digits(), Hud()
    bounds = {}

    def load(path, key):
        view = portrait(cv2.imread(str(path)))[0]
        if key not in bounds:
            read = hud.read(view)
            bounds[key] = layout(len(view), read.tv, read.clock_y)
        x, y, r, b = bounds[key]
        return view, cv2.resize(view[y:b, x:r], (W, H), interpolation=cv2.INTER_LINEAR), bounds[key]

    tally = dict(right=0, wrong=0, abstain=0, inactive=0, false=0)
    spent = []
    for match, row, foe, own in labels():
        view, img, box = load(ROOT / f'.cache/phone-tv/label-{match}-{row}.jpg', match)
        start = time.perf_counter()
        got = king.readings(img, digits, view, box)
        spent.append(time.perf_counter() - start)
        for side, truth, seen in (('enemy', foe, got[0]), ('friendly', own, got[1])):
            hp = seen.hp if seen else None
            if truth is None:
                tally['inactive'] += 1
                if hp is not None:
                    tally['false'] += 1
                    print('FALSE', match, row, side, hp)
            elif hp is None:
                tally['abstain'] += 1
                print('abstain', match, row, side, truth)
            elif hp == truth:
                tally['right'] += 1
            else:
                tally['wrong'] += 1
                print('WRONG', match, row, side, truth, hp)
    negatives = sorted((ROOT / '.cache/frames87').glob('*.jpg'))[::args.step]
    for path in negatives:
        view, img, box = load(path, 'frames87')
        start = time.perf_counter()
        got = king.readings(img, digits, view, box)
        spent.append(time.perf_counter() - start)
        for side, seen in zip(('enemy', 'friendly'), got):
            tally['inactive'] += 1
            if seen:
                tally['false'] += 1
                print('FALSE', path.name, side, seen.hp)
    active = tally['right'] + tally['wrong'] + tally['abstain']
    print(f"active {active}: right {tally['right']} wrong {tally['wrong']} abstain {tally['abstain']}")
    print(f"inactive {tally['inactive']}: false readings {tally['false']}")
    data=dict(summary={**tally,'active':active,'stride':args.step,'scope':'Development only. Active examples from 3 replays. Inactive checks include frames87.'})
    (ROOT/'reports/king.json').write_text(json.dumps(data,indent=1)+'\n')
    spent.sort()
    print(f'per frame ms median {1000 * spent[len(spent) // 2]:.2f} max {1000 * spent[-1]:.2f}')


if __name__ == '__main__':
    main()
