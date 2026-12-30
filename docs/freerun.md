# Free-running facts

`vagrant_moses.freerun` runs a program, a snapshot or a tune on the C64 with ROMs and interrupts
and gives what the run was seen to do as [deity-informant-evidence](https://github.com/anarkiwi/deity-informant-evidence)'s
`trace.Facts` ([fields](https://github.com/anarkiwi/deity-informant-evidence/blob/main/docs/trace.md)). It needs the native machine and the `freerun` extra:

```bash
pip install "vagrant-moses[freerun]"          # add images for disk images in drives
```

## Runs

`vagrant_moses.freerun` observes a program on the cycle-exact C64 (`vagrant_moses.machine`)
with the real ROMs (`freerun.real_roms()`, `RomFetchError` offline), the VIC-II, both CIAs and
their interrupts. `freerun.boot(roms)` resets the machine through the KERNAL's reset vector and
runs a driver program until it idles at BASIC's input loop (`vagrant_moses.kernal.READY`).

```python
f = freerun.run(image, entry, frames, segments)        # a PRG: SYS entry
f = freerun.resume(ram, {"pc": pc, "a": a, ...}, frames) # a snapshot: its RAM and registers
f = freerun.resume(ram, regs, frames, chips=vsf_bytes)    # ... and its chips (x64sc VSF)
f = freerun.play(image, segments, ((init, port), (play, port)), songs, frames, quiet=True)
f = freerun.observe(machine, roms, cycles, calls, repeat, every, segments, regs)
```

For a cartridge or datasette, pass the media to `run`, `play`, `observe`, `resume`,
`states`, `stages` or `who_writes`. Use `where` on the resulting states.

```python
facts, state = freerun.run(b"", None, 20, (), cartridge=crt, end=True)
states = freerun.states(b"", None, frames, tape=tap, tape_play=(1,), inputs=keys)
```

- `cartridge` takes CRT bytes or a `vagrant_moses.cartridge.Cartridge`. The CPU reads
  the reset vector with the cartridge mapped. With `entry=None` (`entries=None` for
  `play`), tracing starts at reset for a cartridge or BASIC READY otherwise.
  Explicit calls and resumed registers take precedence. A VSF keeps its chip state.
- `tape` takes TAP bytes or pulse lengths in cycles. `tape_play` schedules PLAY at
  zero-based frame numbers, or accepts pairs like `((1, True), (50, False))` to
  press PLAY and then STOP. The native machine applies the key at the start of
  the specified frame and preserves pending events when cloned.
- `inputs=[(5, "freeze")]` presses the cartridge freeze button at the start of
  frame 5. Other input events count cycles from the run's start.
- `freerun.start(m, roms, cartridge=crt, tape=tap, tape_play=(1,), inputs=keys)`
  boots and returns a caller-built machine configured with the same ROMs.
  Run it directly with `m.run(m.cycle + frames * freerun.frame_cycles(m.ntsc))`
  or pass it to `freerun.observe`.
- `Facts.cart_reads[(pc, bank)]` lists data addresses read from ROML or ROMH.
  For each start, `Facts.banks[pc]` lists packed mappings. Bits 0–2 hold the CPU
  port, bits 3 and 4 indicate asserted EXROM and GAME, bit 5 selects cartridge
  RAM, bit 6 indicates a cartridge and bits 7 and above hold the bank number.
- `RunState.cart_state` holds the cartridge mapping and `RunState.tape_position`
  counts pulses passed. Each is `None` without the corresponding medium.

- `run` places the `segments` of `image` on the booted machine and enters `entry` as `SYS` does,
  from an idle loop of three bytes in free RAM. When the program returns, the machine idles
  there with interrupts enabled. Everything after the entry is traced, interrupts included.
- `resume` loads a 64 KiB RAM (a VICE snapshot's) over the booted machine and leaves `READY`
  with the snapshot's registers and CPU port. The chips keep the booted KERNAL's state. With
  `chips`, the bytes of the x64sc snapshot (VSF) the RAM came from, the machine is instead
  built by `vagrant_moses.vsf.machine`: the CIAs, VIC-II (beam, raster compare, interrupt
  latch and mask, colour RAM), SIDs and REU hold the snapshot's state, PAL or NTSC follows its
  VIC-II, and the run starts at `pc` with no boot state. What does and does not transfer is
  the `docs/c64.md` (*VICE snapshots*).
- `play` calls init per song (A the song less one) and then play once a video frame by
  default. Pass `cia_songs=(1, 3)` to pace songs 1 and 3 by CIA1 timer A. Each play entry
  samples the current latch through `kernal.jiffy` for the interval to the next call.
  Deadlines accumulate from the first call, so time spent executing play counts toward the
  interval. The run budget stays in video frames, including init. A caller of `observe` can
  likewise pass `every=kernal.jiffy` or another function of the machine returning cycles.
  Each entry runs under the
  `$01` given and with the interrupt flag set. With `quiet` (a PSID), every interrupt source is
  masked first, as sidplayfp's driver does (`freerun.mask`). Without it (an RSID), the KERNAL's
  interrupts stay live and idle time is traced. Only calls are traced when there is a play.
  The facts of the songs are joined (`Facts.union`).
- `observe` is the common core over a booted machine: `calls` (`freerun.Call(pc, a, port,
  sei)`) in turn from the idle loop, then `repeat` every `every` cycles; or, with `regs`, a free
  run from those registers.

Each run is one native pass on the machine itself: the SMC recorder and trace
(`smc.Recorder`, `smc.Tracer` with `smc.trace_table()`) give the starts, edges, stored values,
page-1 ranges, stack heights, bank bits, fetched opcodes and data addresses per start, and the
interrupt kinds entered per handler, with no Python call per instruction. The opcode table
reads at the operand of the undocumented `NOP` zp/abs/abs,X forms, as the CPU does; `JSR`,
`BRK`, `PHA` and `PHP` store only by their pushes.

`entries` names each handler the CPU entered while the trace was open `nmi`, or `irq` for an
IRQ source or `BRK` (through the IRQ vector). `entry_beams` gives the raster `[line, line
cycle]` (`machine.beam`) of each distinct position the CPU began entering a handler at, from
the machine's entry events. The handler of each event is the first instruction fetched after
the entry's vector read.

`io_beams` gives, per I/O access site `(pc, addr, kind)` (`kind` `"read"` or `"write"`, `addr`
as the CPU addressed it, mirrors unfolded), the raster `[line, line cycle]` of each distinct
position the access was made at while the trace was open. The accesses are those to
`$D000-$DFFF` that reached a chip (VIC-II, SID, colour RAM, CIAs, I/O 1-2), so not RAM or
CHARGEN under the I/O page; each is placed on its own bus cycle. Dummy accesses are left out, so a read-modify-write of a register is one read
and one write. As in `entry_beams`, a site's list holds each beam position once, ascending, so
it is bounded by the positions of a frame. In JSON it is a list of `[pc, addr, kind, beams]`.
`Facts.union` joins both per key.

These beams, the [facts per mapping](https://github.com/anarkiwi/deity-informant-evidence/blob/main/docs/trace.md) and the end state's SID registers are folded once
a frame, [natively](#watching-a-free-run), from the instruction history and
CPU access capture ([native.md](native.md)), so `observe` takes a machine with neither armed (`ValueError`).

### Inputs

```python
from vagrant_moses import inputs
press = inputs.key_events(inputs.petscii("A"), 30_000, 2_000, 0)  # A down at 30000, up 2000 later
f = freerun.run(image, entry, frames, segments, inputs=press)
f = freerun.run(image, entry, frames, segments, inputs=[(20_000, "joy", 2, inputs.JOY_FIRE)])
```

`run`, `resume`, `play`, `states`, `stages` and `who_writes` take `inputs`
including `(frame, "freeze")` and cycle-based events `(cycle, kind, *args)` such as `("key", row, col, down)`, `("joy", port, bits)` and
`("restore", down)` ([c64.md](c64.md), *Joysticks, RESTORE and the input
schedule*). `cycle` counts from the run's start: the machine's cycle when the traced run (or
the run `states` cut) begins, the cycle `RunState.cycle` and `Stage.cycle` count from; for
`resume`, the resumed state's; for `play`, each song's own start. They are scheduled on the
machine before the run and applied natively at the start of their cycle. Pending events survive
`clone()`, so the passes of `states`, `stages` and `who_writes` and each stage's fork see the
same inputs at the same cycles, and the facts and states are the same for the same inputs. A
negative cycle, or an event the machine does not take, is a `ValueError`.

### Disk drives

```python
from vagrant_moses.images import disks
disk = disks.load("game.d64")                      # vagrant_moses.drive.Disk (MfmDisk: a D81)
f = freerun.run(image, entry, frames, segments, drives=[(8, "1541", disk)])
f = freerun.run(image, entry, frames, segments, drives=[(8, "1571", None), (10, "1581", None)])
```

`run`, `resume`, `play`, `states`, `stages` and `who_writes` take `drives`, entries `(unit,
model, disk)`: `unit` 8 to 11, `model` `"1541"`, `"1571"` or `"1581"` and `disk` a
`vagrant_moses.drive.Disk` (a 1581's `MfmDisk`) or None for an empty drive. Each is put on
the machine's serial bus with `Machine.attach_drive` ([drives.md](drives.md)) before the run starts, once per machine (per song for `play`); the DOS ROMs
come from `vagrant_moses.roms.drive_rom`. A drive runs as from the machine's cycle 0, so it has
booted by the time the run starts. `clone()` copies the bus with its drives, their disks and the
lines, so the passes of `states`, `stages` and `who_writes` and each stage's fork see the same
drives in the same state at the same cycles, mid-transfer included. A `RunState` holds each
drive's RAM and registers too ([Drive state](#drive-state)). An entry that is not `(unit, model, disk)`, an unknown model, a
unit outside 8 to 11 or attached twice, or a disk of the wrong kind is a `ValueError`. Without
a drive on a unit, the KERNAL's serial routines find no device there (`ST` `$80`).

The drives live in `vagrant_moses.peripherals`, with the input schedule: `peripherals.attach(m,
drives)`, `peripherals.schedule(m, inputs)` and `peripherals.prepare(m, inputs, drives)` for
both.

#### Drive facts

```python
f = freerun.run(image, entry, frames, segments, drives=[(8, "1541", disk)])
f.drives[8].starts                                 # the 1541's own instruction starts
```

`Facts.drives` holds, per attached unit, the `Facts` of that drive's CPU over the observing pass
(`run`, `resume`, `play`, `observe` and each stage of `stages`), in the drive's own address
space: a 1541's DOS ROM at `$C000-$FFFF`, its RAM at `$0000-$07FF`. Code a program uploads with
`M-W` and runs with `M-E` or a `U` command shows up at its drive RAM addresses. Each drive is
traced by the `smc.DriveTracer` ([drives.md](drives.md), *Drive smc trace*),
armed on the machine that runs, for every instruction the drive starts over the whole pass,
whatever the C64's calls and idle time; a drive attached at the run's start boots inside it, so
its DOS start-up is traced too. Its facts are lifted as the C64's are (`peripherals.lift`):

- `starts`, `edges`, `writes`, `page1`, `fetches` and `accesses` mean what they mean for the
  C64. A store to a VIA, CIA or disk controller register is a write valued by the register.
- `entries` names each handler the drive's interrupts entered `irq` (a chip's IRQ or `BRK`).
- `heights` and `banks` are empty: a drive's CPU has no call to measure heights from and no
  bank bits. `entry_sp`, `entry_port`, `entry_beams`, `io_beams` and `ea` are empty: the host
  makes no calls on a drive, there is no raster or I/O window and no recorder watches it.
- A drive's own `drives` and `copies` are empty.

`states`, `who_writes` and the candidate pass of `stages` do not trace the drives.

#### Drive state

```python
f, end = freerun.run(image, entry, frames, segments, drives=[(8, "1541", disk)], end=True)
end.drives[8].ram[0x0500:0x0506]                   # drive code uploaded with M-W
end.drives[8].pc, end.drives[8].sp                 # the drive CPU's registers
```

`RunState.drives` is `{unit: DriveState}`, one per attached drive: `ram`, a `uint8` array of the
drive's RAM from its address 0 (`peripherals.RAM`: 2 KiB for a 1541 or 1571, 8 KiB for a
1581), read with `Machine.drive_read`, and the CPU's `pc a x y sp p` from
`Machine.drive_cpu`. Without drives it is `{}` (`peripherals.NO_DRIVES`, which refuses changes).
`states`, each `Stage.state` of `stages` and an end state carry it. `Facts.drives[u].writes`
holds every value a drive address took, the DOS RAM test's included, so the bytes there at a
point of the run come from the drive state, not the facts.

`snapshot(machine, t0, sid, drives)` reads the `drives` given (as `run` takes them): the machine
does not say which model a unit is, and the model sets the RAM's size. `peripherals.DriveState`,
`peripherals.drive_states(machine, drives)` and `peripherals.snapshot` live with the drives;
`freerun.RunState` and `freerun.snapshot` are the same objects.

### End state

`run`, `resume` and `play` take `end`: with `end=True` they give `(facts, state)`, the `Facts`
as without it and the `RunState` where the observing pass stopped, `cycle` counted from its
start, its drives, and its `sid` from the CPU's SID writes over the pass. `play` gives
`(facts, {song: state})`, one per song's machine. `stages(..., end=True)` gives `(stages, state)`, the state
`states(..., at=["end"])` gives, taken in the stages' own replay pass. `observe` takes `end` as the drives attached
to its machine (`()` for none) and gives the same pair. The default `end=False` returns `Facts`
alone, so callers that do not ask are unchanged.

The state stays out of `Facts`: facts are what a run shows, merged across runs, songs and stages
by `union` and kept by `to_dict`; a machine's state is one point of one run, and two runs' states
do not merge. It is the observing pass's own last state, taken with no further pass;
`states(..., at=["end"])` repeats the run in passes of its own.

### Copies

```python
f = freerun.run(image, entry, frames, segments)
f.copies            # [[0x0400, 0x0866, 9, False], [0xD000, 0x086F, 6, True], ...]
```

`Facts.copies` lists the C64 CPU's copies over the observing pass (`run`, `resume`, `play`,
`observe` and each stage of `stages`), while the trace's phase is open (as for `io_beams`). Each
entry `[dst, src, length, under_io]` is a run of bytes stored at `dst..dst+length-1`, each the
value, unchanged, most recently loaded from the matching byte of `src..src+length-1`.
The same runs grouped by store instruction are available as `Facts.copy_pcs[pc, mapping]`.
Each group merges adjacent bytes independently. A byte copied by multiple instructions
appears in every applicable group. The mapping is that of the storing instruction, as in
[Mappings](https://github.com/anarkiwi/deity-informant-evidence/blob/main/docs/trace.md). `for_bank(mapping)` selects
the matching groups and rebuilds `copies` from them. Earlier traces without store sites
retain their aggregate copies and have an empty `copy_pcs`.

A `src` is the address the CPU loaded from, under a cartridge's ROML or ROMH window too, so
the same `src` names a different byte in each bank. `Facts.cart_copies[pc, bank]` keeps the
runs loaded from each cartridge bank, whatever bank is mapped when the byte is stored.

The KERNAL tape and serial LOAD stores from the device buffers at `$BD` and `$A4` are
excluded while the KERNAL is mapped. Program copies from those addresses remain visible. They come
from the copy provenance recorder ([native.md](native.md), *Copy provenance*), armed on the machine that runs and taken every frame, in `vagrant_moses.copies`:

- A byte is copied when a load (`LDA`, `LDX`, `LDY`, `LAX`, not immediate) sets a register's
  origin and a store writes that register with it; `TAX`, `TAY`, `TXA`, `TYA` and the stack
  (`PHA`/`PLA`) carry the origin. Any ALU operation (`EOR`, `ADC`, a shift, ...) clears it, so a
  decrypted or transformed byte is never a copy.
- Only stores that reached RAM count, under a ROM or the I/O area included, and only loads that
  reached RAM, a ROM or a cartridge window: a store to an I/O chip (colour RAM included) or the port, and a value
  read from one, are not copies. `under_io` is true for a run stored to the RAM under the I/O
  area (`$D000-$DFFF`, I/O banked out).
- The distinct `(dst, src, under_io)` byte pairs are kept: a byte copied from several sources
  is in a run for each, and one copied again from the same source once. Pairs whose `dst` and
  `src` both step by one, with the same `under_io`, merge into a run, whichever order the bytes
  were stored in. Runs are sorted by `dst`, then `src`.
- `copies_dropped` counts the copies the bounded log dropped before they were taken;
  it is `0` unless more than `copies.LIMIT` copies were made within one frame.

`states`, `who_writes` and the candidate pass of `stages` do not record copies.

### Run states and stages

`states` and `stages` repeat a `run` (an `int` entry) or a `resume` (a dict of registers as
`entry`, with `image` as the whole RAM and, with `chips`, a snapshot's chip state) and
conclude from it.

```python
end, unpacked = freerun.states(image, entry, frames, segments, at=["end", "unpacked"])
for s in freerun.stages(image, entry, frames, segments):           # [Stage]
    s.pc, s.cycle, s.end, s.facts, s.state
freerun.states(state.ram, state.regs(), frames)                     # go on from a state
```

Pass `history=callback` to `stages` to receive `callback(machine, instructions, writes)`
at the initial cut, subsequent stage cuts and at least once per frame through the end.
The writes are the same mapped bus records as `bus(machine, writes)`. Treat both the
machine and shared writes as read-only. Instructions arrive in native cycle order, as a
structured array when the machine supplies `history_array` or a list of `C64Instruction`
records otherwise. History can include the instruction already in progress at launch.
An instruction and its stores may straddle batches, so correlate by absolute cycle.

`capture_frame` launches with the same entry, inputs, drives and media as `stages`.
It returns the last of N complete rasters. An initial partial raster contributes setup
writes and does not count toward N. A stage run measures elapsed cycles, so compare
the absolute beam frame and fetch cycles when matching pixels across runs.
Pass `progress=callback` to receive `callback(completed, total)` after each complete frame.

```python
from vagrant_moses import video

raster = freerun.capture_frame(image, entry, frames, segments)
pixel = video.render(raster).pixel(16, 4)
```

A `RunState` is the machine before the instruction at its `pc`, `cycle` cycles from the
run's start: the registers (`pc a x y sp p`), the CPU port (`port_dir`, `port_data`: `$00`
and `$01`), and `uint8` arrays of the 64 KiB `ram`, the `colour` RAM's nybbles and the `vic`,
`cia1` and `cia2` registers as the machine holds them. The machine holds no SID, so `sid` is
the last value the run wrote to each of its 32 registers (0 for none). With `jammed`, the CPU
stopped at a `JAM` at `pc`. `line` and `line_cycle` are the VIC-II beam's raster line and
line cycle there (`machine.beam`), so a stage's cut has its beam as `stage.state.line`.
`regs()` gives what `resume` takes. `snapshot(machine)` gives the state of any machine, and
`drives` its drives' ([Drive state](#drive-state)).

A `Cut` (or the text `freerun.cut` parses) names where `states` takes one. A cut the run never
reaches gives None.

| Cut | Text | State |
|---|---|---|
| `Cut("pc", a)` | `pc=$C000` | before the first execution of `a` |
| `Cut("cycle", n)` | `cycle=1000` | before the first instruction from cycle `n` |
| `Cut("stage", k)` | `stage=2` | at stage `k`'s cut; stage 0 is the run's start |
| `Cut("unpacked")` | `unpacked` | at the last stage's cut |
| `Cut("end")` | `end` | at the first instruction from the run's last cycle, or the `JAM` |

A stage starts at the first execution of a byte the run wrote since its start, or since the
stage cut of the run of written addresses the byte lies in. Each address cuts once, so code
that keeps rewriting an instruction is one stage. Execution through ROM does not cut, so a
decruncher whose output BASIC then runs cuts where the program's own code is first executed.
The cuts are by byte, so a decruncher that writes over its own stub, its packed data or the
pages the program was loaded to cuts there too.

Each `Stage` has its cut (`pc`, `cycle`), the cycle the next stage starts at or the run ends
(`end`), the `Facts` of its cycles alone and its `RunState` at the cut (for stage 0, the
machine before the entry).

The passes behind them, each from the same start:

1. The native trace of the whole run (stages only): the starts it stores a new byte to.
2. A pass trapping those starts and the cut pcs finds the cut cycles; a cycle cut runs to its
   cycle and traps the next decode.
3. A replay runs to each cut cycle, takes the state there and, for a stage, a `clone()` the
   stage's facts are observed on (one native pass, as above) up to the next cut.

### Value search and who writes this

```python
freerun.where(states_or_stages, value)    # [[addr, ...] per state]: value a byte or bytes
w = freerun.who_writes(image, entry, frames, lo, hi, segments, at="end", limit=4096)
w.last[addr]   # {"kind", "pc", "op", "cycle"}: the last write that changed the byte
w.log          # [{"cycle", "addr", "pc", "value", "old", "op", "kind"}, ...], oldest first
w.dropped      # writes the log lost past `limit`
```

`where` searches the RAM of each `RunState` (or `Stage`'s state; None stays None) for a byte
or a byte string and gives its ascending start addresses. `who_writes` runs as `states` does
(`entry` an `int` or a dict of registers, `chips` as `resume`) up to the cut `at` (None if
the run never reaches it), with the recorder armed: `Recorder.writers(lo, hi)` for
each byte's last writer and `Recorder.watch(lo, hi, limit)` for the latest `limit` writes,
a store of the value already held included. `kind` is one of `smc.WRITERS` (`cpu`,
`irq_push`, `nmi_push`, `brk_push`, `reu_dma`, `cpu_port`, ...); `op` is the opcode for
`cpu` and `cpu_port`, else None; `cycle` counts from the run's start (a push: its handler's
first decode). The host's own writes (the call frame, the CPU port) are not kept.

## Caller-owned machines and access streams

After `freerun.start`, use `freerun.FrameHost(machine, mark=callback)`
and `host.run_frames(n)`. Each callback receives a one-based number and
the absolute cycle at a completed video period. Pass `site=pc` to mark
visits to a specific instruction instead. The caller can retain the
machine's SID devices, input schedule and attached media.

With `first=Call(...)`, supply the loaded `segments` to keep the idle
loop out of the program. The host clears the last-load marker at init.
With `repeat=Call(...)`, marks occur at play entries and a successful
run completes n returns. Supply `every=kernal.jiffy` for CIA pacing and
`budget=cycles` on run_frames for initialization and call overhead.
For a custom trap, configure `idle=return_pc` and use `host.enter(call)`
to enter a routine with the return address on the stack.

`freerun.stages(..., accesses=callback)` streams instruction starts,
CPU transfers and bus writes from the same replay. The callback receives
the machine and three arrays, initially empty, then at most one video
period apart. Keep the initial RAM and register values and apply writes
in cycle order to interpret mapped accesses. Transfers include dummy
cycles. Match their absolute start cycles to instruction history across
batch boundaries. Overflow raises an error. Streaming avoids embedding
a full bus trace in every serialized set of aggregate facts.

Use the same `accesses` callback on `FrameHost.run_frames` to capture a
caller-owned machine. Leave history and transfer recording unarmed.
The host enables them for the pass and releases them on return.

## Watching a free run

`Watch(table, devices, cart, sid, sentinel, frame)` folds the records of the
instruction and access rings for `vagrant_moses._run_watch`.
`take(rows, bus, marks, origin, last)` reads each record of a batch once. An instruction is
observed where the last of `marks`, `(cycle, open)`, at or before its start is open and it is
not at `sentinel`; an access belongs to the instruction it started in, and those of the batch's
last instruction wait for the next take unless it is the `last`. `rows()` gives the distinct
`edges`, `fetches`, `accesses`, `cart_reads` and `io` rows, each packed in a uint64, ascending,
`entered()` the first instruction after each interrupt vector read and `sid()` the last value
written to each SID register.

`Copies(fields, memory, cart, loaders, kernal)` folds the copy log for `vagrant_moses.copies`:
`read(log)` gives the cycles of the copies from memory to RAM, `keep(mappings)` keeps those
whose mapping is not -1, and `pairs()` gives the distinct pairs per store and per cartridge
load. Both classes raise `ValueError` for records whose fields are not where they read them.
