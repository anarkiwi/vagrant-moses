# Interrupt-driven SID playback

Install `vagrant-moses[sid]` for SID file parsing, the driver assembler,
audio and compressed traces. The Python machine also needs `[cpu]`.
`sidhost.InterruptHost` boots a decoded PSID or RSID payload with the
libsidplayfp interrupt driver. It accepts a zero-based subtune and
uses the header clock unless `clock="PAL"` or `clock="NTSC"` overrides it.
BASIC RSIDs require an interpreter and are rejected.

```python
from pathlib import Path
from pypsid import SidFile
from vagrant_moses import sidhost, sidstream

tune = SidFile.parse(Path("music.sid").read_bytes())
host = sidhost.InterruptHost(tune.header, tune.image)
host.run(host.clock_hz)
sidstream.write_trace("music.csv.zst", host.drain_raw())
for model, chip in zip(host.models, host.chips):
    writes = chip.drain_writes()
    pcm = sidstream.render(sidstream.new_sid(model, clock_frequency=host.clock_hz),
                           writes, host.cycle)
```

`host.machine` is the live C64. `host.start` is the driver reset cycle.
`run(cycles)` advances by a relative number of cycles. The machine clock
and logged write times are absolute. `host.frame_cycles` gives the
video period. A player can issue several interrupt-driven calls per
video frame. Each device in `host.chips` follows header order with
the corresponding model in `host.models`.

## Captures

`raw` lists register changes as `(cycle, chip, register, value)` and
interrupt events as `(cycle, None, None, name)`. The chip index starts at
zero. A write precedes a simultaneous interrupt raise. `rows()` adds the
cycles since each NMI, VIC IRQ and CIA IRQ raise. `handler_sources(rows)`
attributes writes to the innermost active handler when the trace includes
RTI events. A BRK retains the current source until its return.

`drain_raw()` takes the accumulated changes and events. Each chip's
`drain_writes()` independently takes all writes, including repetitions.
For long captures, consume both logs after each block. Pass the concatenated
raw batches through a single `timed_rows` iterator or a single `write_trace`
call so that deltas cross block boundaries. Retain each audio synthesizer
between blocks. Use [device logging](devices.md) for additional provenance.

## Custom hosts

Use `driver(header, len(image))` to inspect the assembled bytes, labels and
relocated address. `boot(machine, header, image, subtune, tune_ntsc, poweron, vic)`
installs the driver and payload on an existing machine and returns the
reset cycle and idle address. `resolve_ntsc(header, clock)` gives machine
and tune NTSC flags. The optional `poweron` sequence supplies RAM writes
for a booted RSID. `InterruptHost` requests the verified power-on pattern
when omitted and uses KERNAL vectors if unavailable.

An RSID starts on a VIC-II that has held `KERNAL_VIC` since power-on: `$D011 = $9B` and
`$D012 = $37`, as the KERNAL's `CINT` writes them. The chip latches DEN on line `$30`, so
the badlines of the frame init starts in depend on it. libsidplayfp leaves the chip as its
reset does until the driver runs, and an init entered below line `$30` then sees no badline
until the next frame. Pass `vic=()` to `boot` or `InterruptHost` to match its cycles, as a
row-for-row comparison with sidtrace needs. A PSID starts as libsidplayfp starts it.
