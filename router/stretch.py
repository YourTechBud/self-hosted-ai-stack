"""Change how fast speech plays without changing its pitch, while it streams.

WSOLA: overlapping windows are lifted from the input at one spacing and laid
down at another. Each is nudged to where it best continues the last one, so the
waveform lines up across the join and voices do not warble or smear.
"""

import numpy as np

HOP = 480            # 20 ms at 24 kHz: spacing of windows in the output
WINDOW = 2 * HOP     # half-overlapped, so the Hann weights sum to 1
SEARCH = 288         # +/-12 ms: reaches a full pitch period of a low voice

_HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)).astype(np.float32)
FADE_IN, FADE_OUT = _HANN[:HOP], _HANN[HOP:]


class Stretcher:
    """Causal time-stretch for one utterance of s16le mono PCM. speed > 1 is
    faster. Output does not depend on how the input was split into chunks.

    Holds back the last few tens of ms it is given; flush() returns them.
    """

    def __init__(self, speed: float):
        self.speed = speed
        self.input = np.empty(0, np.float32)  # not yet discarded
        self.base = 0          # position in the utterance of input[0]
        self.received = 0
        self.windows = 0       # laid down so far, HOP samples of output each
        self.last = 0          # where the previous window was lifted from
        self.tail = None       # its second half, faded out, awaiting overlap
        self.odd_byte = b""    # chunks can split a sample in half

    def process(self, pcm: bytes) -> bytes:
        pcm = self.odd_byte + pcm
        cut = len(pcm) - len(pcm) % 2
        pcm, self.odd_byte = pcm[:cut], pcm[cut:]
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        self.received += len(samples)
        self.input = np.concatenate([self.input, samples])
        return self._encode(self._run())

    def flush(self) -> bytes:
        """The rest of the utterance, ending at exactly its stretched length."""
        remaining = round(self.received / self.speed) - self.windows * HOP
        if remaining <= 0:
            return b""
        # Enough silence for the search to run past the end of the speech.
        padding = int((remaining + WINDOW) * max(self.speed, 1.0)) + 2 * (WINDOW + SEARCH)
        self.input = np.concatenate([self.input, np.zeros(padding, np.float32)])
        return self._encode(self._run()[:remaining])

    @staticmethod
    def _encode(samples: np.ndarray) -> bytes:
        return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()

    def _run(self) -> np.ndarray:
        """Lay down every window the buffered input allows."""
        out = []
        while True:
            nominal = round(self.windows * HOP * self.speed)
            follow = self.last + HOP  # what would come next at speed 1
            if self.base + len(self.input) < max(nominal + SEARCH, follow) + WINDOW:
                break
            x, base = self.input, self.base
            if self.tail is None:
                start = 0
                self.tail = x[:HOP] * FADE_OUT  # no fade-in on the first window
            else:
                start = self._best_start(nominal, x[follow - base:follow - base + HOP])
            window = x[start - base:start - base + WINDOW]
            out.append(self.tail + window[:HOP] * FADE_IN)
            self.tail = window[HOP:] * FADE_OUT
            self.last = start
            self.windows += 1

            keep = min(start + HOP, round(self.windows * HOP * self.speed) - SEARCH)
            if keep > base:
                self.input, self.base = x[keep - base:], keep
        return np.concatenate(out) if out else np.empty(0, np.float32)

    def _best_start(self, nominal: int, target: np.ndarray) -> int:
        """Near `nominal`, the start whose waveform is most like `target`."""
        low = max(nominal - SEARCH, self.base)
        region = self.input[low - self.base:nominal + SEARCH + HOP - self.base]
        match = np.correlate(region, target, "valid")
        energy = np.concatenate([[0.0], np.cumsum(region.astype(np.float64) ** 2)])
        energy = energy[HOP:] - energy[:-HOP]
        return low + int(np.argmax(match / np.sqrt(energy + HOP)))
