# Listing TAP files

`vagrant_moses.media.read_tap` lists standard KERNAL programs, fast-loader PRGs and unreadable
sections in tape order. It accepts TAP versions 0, 1 and 2. Pulse offsets count
full waves from zero, including paired half waves in version 2.

```python
from pathlib import Path
from vagrant_moses import media

raw = Path("demo.tap").read_bytes()
for member in media.read_tap(raw):
    address = int.from_bytes(member.data[:2], "little") if member.data else None
    print(member.name, address, member.error)

def report(path, error):
    print(path, error)

for path, prg in media.iter_prgs("demo.tap", raw, on_error=report):
    print(path, len(prg))
```

Each complete PRG starts with its two-byte load address. A readable program
header followed by missing, turbo or corrupt data retains its name and load
address in the listing. Unidentified sections have empty names and data.
Both carry an `error`. The iterator sends these errors to `on_error` when
provided and continues with complete files. A malformed TAP container
raises `MediaError` unless the iterator has an error handler.

The decoder recognises relocatable and absolute KERNAL headers, checks the
countdown, byte framing, odd parity, XOR checksum and declared data length,
and accepts either verified copy. Copies with complementary byte errors can
supply each other's missing bytes when all readable bytes agree and the
combined checksum passes. Two valid copies with different contents are
ambiguous. A header keeps waiting past unreadable sections for a verified block of its
declared size. Custom turbo formats still require their loader.

Fast-loader records expose `family`, `start` and `end` (exclusive). Turbo Tape 250
yields a file per header and data pair. Bleepload and Bleepload Special yield a
PRG per numbered block. Ace of Aces, US Gold, Freeload (including its 64-byte
pilot variant), Flashload and Atlantis yield a PRG per complete record with
the documented pilot and sync. Flashload includes the end address. Atlantis
uses least-significant-bit-first bytes, big-endian addresses and a required
zero trailer. Each payload must pass its XOR checksum. Blank or repeated
fast-loader names use the family and pulse offset. To inspect only those blocks,
pass PAL full-wave cycle counts to `vagrant_moses.fasttape.programs`.

`MediaFile.header` holds the raw KERNAL header for restoring the cassette
buffer at $033C. It is empty for files without a KERNAL tape header.

Microload uses a negated little-endian length. Firebird uses a little-endian
exclusive end address. Both transmit the least significant bit first.
Hi-Tec and Virgin share a record layout with a screen flag and are
reported together. Where several documented thresholds decode the same
pilot the scanner accepts a single unambiguous verified record.
The [Final TAP format notes and scanners](https://github.com/Geert-Jan77/finaltap-console)
describe the pilots, bit order, lengths and payload XORs.

## Recordings

`vagrant_moses.tapeaudio` converts cassette recordings to pulses. It needs the `audio`
extra to read files.

```bash
vagrant-moses tape convert side-a.wav            # writes side-a.tap; --ntsc for an NTSC C64
vagrant-moses media extract side-a.tap -o prg/
```

```python
from vagrant_moses import media, tapeaudio

pulses = tapeaudio.read_audio("side-a.wav")      # cycles between rising zero crossings
files = media.read_tap(tapeaudio.to_tap(pulses))
samples = tapeaudio.render(pulses, 48000)        # and back to a waveform
```

Channels are averaged. Each crossing is interpolated between its two samples, and
positions become cycles before they are differenced, so rounding does not accumulate.
The first pulse is the time to the first crossing, which keeps the pulses on the
recording's clock. `to_tap` rounds pulses to the 8-cycle TAP unit and keeps pauses exactly.

**Sample rate.** A wave needs two samples, and an error of up to one sample at each end of
a pulse must not carry it over a decision threshold. `required_rate(short, margin)` is
`2 * clock / min(short, margin)`, with `margin` the least distance in cycles from a pulse
width to a threshold. KERNAL tapes need 27.4 kHz and Turbo Tape 250 needs 35.8 kHz by this
bound. Only the signal's sign matters to a clean recording, so its bit depth does not.

`tape convert --repair` also corrects speed, noise and dropouts
([tap-recovery.md](tap-recovery.md)).
