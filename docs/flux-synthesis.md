# Synthetic GCR flux

Use `vagrant_moses.images.synthesize_flux` with a `Disk`, `D64`, `G64` (including
G71) or `P64`. It returns an indexed `SCP` whose tracks also work with the
KryoFlux stream writer.

```python
from pathlib import Path
from vagrant_moses.images import read_d64, synthesize_flux, write_scp, write_stream

source = read_d64(Path("test.d64").read_bytes())
capture = synthesize_flux(source, revolutions=3, jitter=0.05, seed=14, progress=True)
Path("test.scp").write_bytes(write_scp(capture))
for number, track in capture.tracks.items():
    cylinder, side = divmod(number, 2)
    Path(f"track{cylinder:02d}.{side}.raw").write_bytes(write_stream(track))
```

The default is three revolutions at the disk's spindle speed or 300 rpm.
Set `rpm` to override it. The SCP header allows 1–255 revolutions. Each
`FluxTrack` uses a 40 MHz clock and carries an index at the start of every
turn plus the end of the last turn. If any track lies between full cylinders,
each cylinder step represents a halftrack and the SCP header signals 96 tpi.
Gaussian jitter defaults to zero. Its standard deviation is in cells, using
the mean cell width for a variable-speed G64 track. The seed defaults to zero.

## Injecting defects

```python
capture = synthesize_flux(
    source, seed=73, weak={2: [(512, 1024)]}, no_flux={20: [(5000, 2400)]}
)
```

Keys follow G64 numbering on every input. Track 1 has key 2, track 1.5 has
key 3, and track 10 has key 20. Combine a key with `g64.SIDE1` using bitwise
OR for the second side. Each pair gives a start cell counted from the index
and a length in cells. A span may wrap through the index. P64 spans use the
cell count recovered by `p64.track_cells`.

Each weak cell independently emits a pulse with probability 1/2 each turn.
The synthesiser also honours a disk's existing weak mask and a P64's pulse
strengths. No-flux spans suppress pulses before jitter, including weak pulses.
The SCP reader skips turns with zero transitions, so leave some pulses
outside a no-flux span for SCP round trips.

For a single bit array, `simulate_flux(bits, zone, revolutions, jitter=0.0,
rpm=300.0, rng=None)` returns transition and index times in seconds. This
helper uses the zone's nominal cell width, with pulses a quarter cell after
each one bit begins. Pass an integer seed or NumPy generator as `rng`.
