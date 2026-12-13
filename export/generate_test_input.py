#!/usr/bin/env python3
"""Create a deterministic synthetic 10-second stereo WAV for pipeline tests.

This is test input, not a model reference or a substitute for a musical test.
"""
import math
from pathlib import Path
import struct
import wave

RATE = 48_000
SECONDS = 10
DEST = Path(__file__).resolve().parents[1] / 'tests/fixtures/input_10s.wav'


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        raise SystemExit(f'Refusing to overwrite {DEST}')
    with wave.open(str(DEST), 'wb') as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        for start in range(0, RATE * SECONDS, 4800):
            data = bytearray()
            for i in range(start, min(start + 4800, RATE * SECONDS)):
                left = round(8000 * math.sin(2 * math.pi * 220 * i / RATE))
                right = round(8000 * math.sin(2 * math.pi * 330 * i / RATE))
                data.extend(struct.pack('<hh', left, right))
            wav.writeframesraw(data)
    with wave.open(str(DEST), 'rb') as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (2, 2, RATE, RATE * SECONDS)
    print(f'Wrote {DEST}: 48 kHz, stereo, PCM16, 10 seconds')


if __name__ == '__main__':
    main()
