# VIC-II scanout

Use a native C64 machine with the optional CPU dependencies installed. Text
that uses the ROM glyphs is drawn from the machine's own character ROM, zeros in
a ROM-less machine. Pass 4096 bytes as `chargen` to use another.

```python
from vagrant_moses.raster import capture
from vagrant_moses.video import render

trace = capture(machine, frames=10)
frame = render(trace)
print(frame.pixel(120, 75))
print(list(frame.intervals()))
```

`video.screenshot(machine, path=None, palette=PALETTE)` returns the next complete
frame and writes it to `path` as a PNG. It is drawn on a clone, so the machine and
the accesses it has captured stay as they were; as `clone`, it is refused while the
SMC recorder is armed. `frame.write_png(path, palette=PALETTE)` writes any frame.
`video.PALETTE` is the RGB of the 16 colours as x64sc shows them by default on a PAL
machine; pass another uint8 [16, 3] array for other colours.

Capture owns the SMC recorder during execution and advances the machine.
It skips the initial partial raster, then renders the last complete frame
requested. A progress callback receives the number of complete frames and
the requested total. The recorder keeps the latest setup stores to RAM and
colour memory, all VIC and CIA2 register writes, and the last frame's stores.
`trace.changes()` gives VIC and bank writes in beam order including setup.
`Recorder.bus_watch` timestamps CPU stores at the transfer, splitting I/O
read-modify-write cycles. The ordinary watch retains instruction attribution.

`frame.pixels` is a 200 by 320 array of palette indices. The origin is the
top-left of the active window at raster line 51. Screen matrix bytes and
colour nibbles latch on bad lines. Character and bitmap fetches use the
layout and bank at each graphics access, including the VIC character ROM
windows. Sprites use the pointer table at DMA time. Each interval describes
the area of the frame using a memory region, with inclusive raster lines
and a horizontal start and width. Its size describes the layout, including
bytes that may never be fetched. Pixel sources identify the individual
bytes, fetch cycles and their supplying stores since capture began. An
opaque sprite's sources include the graphics underneath it.

Scanout models ordinary text, extended background text, bitmap, multicolour,
scrolling, sprite expansion and priority. Register sampling is at CPU cycle
resolution. Subcycle colour latency, border opening, sprite crunch,
unstable bad lines, cartridge VIC bus overrides and analogue output are
outside this model.

To compare indexed active windows with x64sc, install vice-driver 0.8.1 or
later, build the headless image from tools/vice/Dockerfile, then run
`VICE_SCANOUT=vagrant-moses-vice:3.10 pytest -n0 tests/test_raster.py`.
The fixtures supply their own character and sprite data. The ROM files
used for boot stay in the emulator image.
