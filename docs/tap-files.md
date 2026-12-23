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
ambiguous. Custom turbo formats still require their loader.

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
