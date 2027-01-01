# vagrant-moses

A standalone C64 machine model: the memory map, the `$01`-banked bus and ROMs
(sidplayfp's ROM-less set, or the real ones fetched and SHA-256 verified into a cache),
the VIC-II, two CIAs and any number of libresidfp SIDs over a shared two-phase event scheduler, a cycle-exact 6510
machine matching libsidplayfp, an optional 17xx REU matching VICE, a datasette reading and writing TAP tapes, KERNAL file/keyboard traps, the power-on RAM, the
installed-interrupt-vector discovery, the ROM-free IRQ dispatch path, and native
extraction of files from release media (zip/gzip, d64/d71/d81, t64, p00).

Python with NumPy, retrochipmap, retrochipformat and vice-driver (wheels also carry a native Rust `Machine`); the CPU-driven parts (`Machine`, `flat_mpu`,
`KernalHost`) run on jennings via the `cpu` extra; the media CLI's progress bar
needs the `cli` extra, cassette recordings the `audio` extra and `vagrant_moses.freerun`, the observed facts of a
program, snapshot or tune running free, the `freerun` extra. The native SID is libresidfp, built in from the pinned pylibresidfp
sources; the pure-Python twin uses pylibresidfp (the `sid` extra). The I/O chips are also a
device for jennings’ proofs. The optional [SID host](docs/sidhost.md) runs decoded PSID and RSID payloads from pypsid.

## Install

```bash
pip install -e ".[cpu]"            # add ".[sidorder]" for sidorder
```

## Use

```python
from vagrant_moses import Cia, Machine, NativeSid, Scheduler, Vic, c64

mem = bytearray(c64.poweron_ram())                       # 64 KiB power-on image
vec, kernal = c64.installed_vector(mem, written, (lo, hi))
entry_pc = c64.install_irq_entry(vm, vec, kernal, img=(lo, hi))

sched = Scheduler()
vic = Vic(sched, ntsc=False, irq=lambda on: ..., set_ba=lambda on: ...)
cia = Cia(sched, interrupt=lambda on: ..., new=False)

machine = Machine(sids={0xD400: sid_device})            # cycle-exact C64
machine = Machine(sids={0xD400: NativeSid("6581"),       # libresidfp chips, read lazily
                        0xD420: NativeSid("8580")})
capsule = machine.device(entry=[(0, 0xDC0D, None)])      # jennings.device.v1 for proofs
machine = Machine(reu=512)                               # with a 1750 REU at $DF00
machine = Machine(roms={0xE000: kernal})                 # a real KERNAL, ROM-less elsewhere
machine = Machine.from_vsf(vsf, ram, regs)               # resume a VICE x64sc snapshot
machine.ram[0x1000:0x1000 + len(code)] = code
machine.run(machine.reset(0x1000) + 985248)              # one PAL second
machine.set_key(1, 2, True)                              # hold A (PA1/PB2, VICE keyarr order)
machine.schedule_inputs([(machine.cycle_of(f, 0, 0), "joy", 2, 0x10)])  # fire on port 2 at frame f
machine.insert_tape(tap_bytes); machine.tape_play()     # a TAP image in the datasette
fork = machine.clone()                                   # independent, cycle-identical copy

from vagrant_moses import Program, R, run_forks

p = Program(budget=985248, marker=frame_pc)              # a driver program, run natively
p.key(1, 2).count_to(frame_pc, 10).ld(R[0], 0xC000).out(R[0]).halt(0)
outcome = machine.run_program(p)                         # Outcome(status, code, cycle, frames, outputs)
outcomes = run_forks(machine, [p] * 1000)                # each on its own fork, on all cores
```

```python
from vagrant_moses import iter_prgs

for path, prg in iter_prgs("release.zip", blob):        # zip -> d64.gz -> d64 -> PRG
    ...
```

```bash
pip install "vagrant-moses[cli]"
vagrant-moses media extract dl/ -o prg/                 # prints sha256 size $load path
pip install "vagrant-moses[audio]"
vagrant-moses tape convert side-a.wav                   # a cassette recording to side-a.tap
vagrant-moses tape convert --repair side-a.wav          # and repair damaged programs
```

## Docs

- [The machine model: memory map, bus, ROMs, chips, machine, REU, VICE snapshots, KERNAL (boot, load, typing) and IRQ dispatch](docs/c64.md)
- [VIC-II scanout, pixel provenance and VICE comparisons](docs/raster.md)
- [Devices: the libresidfp SID, canonical device state, external inputs, the datasette and TAP images, cartridges, and the jennings device](docs/devices.md)
- [The native machine: Rust port, hooks, clone, state digest, driver programs and batched forks, the segment profiler, the call-stack profiler, the SMC recorder, native call queue and interrupt frames with budgets, threading, verification](docs/native.md)
- [Free-running facts: programs, snapshots, tunes, cartridges and tapes with inputs and drives, run states, stages, copies, who writes a range](docs/freerun.md)
- [VICE binary monitor over TCP, the in-process monitor, its clock and run recorder, drive checkpoints and CPU history](docs/binmon.md)
- [SID write order and hard restart: event patterns, the order cover, the settled hard restart](docs/sidorder.md)
- [1541, 1571 and 1581 drives: Python and Rust API, GCR and MFM tracks, bus lines, run-until-lines, what is modelled, differences from nybulah](docs/drives.md)
- [Hardware register names and values in words: SID, VIC-II, CIA1, CIA2 and the 1541/1571/1581 drives' chips and job queue](docs/regnames.md)
- [Release media: nested containers, disk geometries, tapes, charsets, and the CLI](docs/media.md)
- [TAP listings, fast loaders and cassette recordings](docs/tap-files.md)
- [Repairing damaged cassette recordings](docs/tap-recovery.md)
- [Disk images: D64/D71/D81/G64/NIB/NBZ/P64, SCP/KryoFlux/IMD to and from drive media, GCR/MFM codecs, track statistics, track classification and disk maps, nybulah names](docs/images.md)

## Licence

The sources are Apache-2.0. The native wheels include libresidfp and are distributed under
GPL-2.0-or-later as a combined work, with libresidfp's licence text in the wheel; the sdist
and pure-Python wheel stay Apache-2.0.

## Develop

```bash
git submodule update --init --recursive                  # pylibresidfp's libresidfp sources
pip install -e ".[dev]" && tools/build_native.sh
black --check src tests scripts && pylint src tests scripts && pytest
```

[SID playback, synthesis and trace export](docs/digi.md)
