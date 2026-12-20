# Listing TAP files

`vagrant_moses.media.read_tap` lists standard KERNAL programs and unreadable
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
