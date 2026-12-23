"""Render WAV input through a SID playback technique."""

import argparse

from . import TECHNIQUES, d418_4bit, frodigi, galway
from .wav import save_wav


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("technique", choices=TECHNIQUES)
    parser.add_argument("wav_in")
    parser.add_argument("wav_out")
    parser.add_argument("--chip", choices=("6581", "8580"))
    parser.add_argument("--rate", type=float)
    args = parser.parse_args(argv)
    module, _, default = TECHNIQUES[args.technique]
    chip = args.chip or default
    options = {}
    if args.rate is not None:
        if module in (galway, frodigi) or not args.rate > 0:
            parser.error(
                "a positive --rate is supported for d418_4bit, mahoney_8bit and pulse_dc"
            )
        options["rate_hz"] = args.rate
    model = {} if module in (d418_4bit, galway) else {"chip_model": chip}
    stream = module.encode(args.wav_in, **model, **options)
    pcm = module.render(stream, chip, **options)
    save_wav(args.wav_out, pcm, 44100)
    print(f"wrote {args.wav_out} ({len(pcm)} samples, {chip})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
