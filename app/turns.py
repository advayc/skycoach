"""Predict a player's next card from plays visible up to their last turn.

Do not use the opposing hand, even when it happens to be shown in TV Royale.
The network was trained on logs, so its scores assume correctly read events.
"""
from __future__ import annotations
import numpy as np

from . import MODEL
from .catalog import read
from .runtime import session, softmax


class NextPlay:
    def __init__(self):
        data = read(MODEL / 'turns.json')
        self.net = session(MODEL / 'turns.onnx', 1)
        self.keys = data['keys']
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.temperature = data['temperature']

    def context(self, foe, own):
        # Most recent 12 plays, the other player's 4 plays, then the first
        # (at most) 8 different cards this side actually played, in order.
        x = np.zeros((1, 24), np.int64)
        now = foe.times[-1]
        prior = [(t,k) for t,k in zip(own.times,own.history) if t<=now]
        for start, cards in ((0, foe.history[-12:][::-1]),
                             (12, [k for _,k in prior[-4:][::-1]]),
                             (16, list(dict.fromkeys(foe.history))[:8])):
            x[0, start:start+len(cards)] = [self.index.get(k, 0) for k in cards]
        def gap(times, n):
            return max(0., now-times[-n])*20. if len(times)>=n else 1200.
        ages = np.array([[now*20., gap(foe.times, 2), gap([t for t,_ in prior], 1)]], np.float32)
        return {'ids':x, 'ages':ages}

    def forecast(self, foe, own):
        if len(foe.history) < 4 or 'barbarian-king' in foe.history:
            return []
        values = self.context(foe, own)
        logits, _ = self.net.run(None, values)
        logits[:,0] = -1e6
        p = softmax(logits/self.temperature)[0]
        order = np.argsort(-p)
        if p[order[0]] < .30:
            return []
        return [dict(key=self.keys[i], probability=round(float(p[i]), 3))
                for i in order[:3] if i and p[i] >= .05]


class TurnWindow:
    def __init__(self, net):
        self.net = net
        self.count = 0
        self.prediction = []

    def update(self, tracker, elapsed):
        foe, own = tracker.foe, tracker.me
        if self.count != len(foe.history):
            self.count = len(foe.history)
            self.prediction = self.net.forecast(foe, own)
        if not self.prediction or elapsed-foe.times[-1] > 9:
            return []
        return self.prediction

