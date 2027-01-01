# Devices

The machine's I/O chips as deterministic devices: the SID through libresidfp, the state of
each chip that any later read or stolen cycle can depend on (as canonical bytes), the
external inputs, and the whole I/O page as a device for jennings' proofs
(`jennings.device.v1`, jennings' `docs/devices.md`).

## The SID

`NativeSid(model)` (no `on_read`) answers `$19-$1C` from a libresidfp chip of `model`
(`"6581"` or `"8580"`) inside the native core; every other register is the decaying bus
value ([native.md](native.md#nativesid)).

- **Instruction addresses.** Set `NativeSid(model, pc=True)` to append the instruction PC
  to each `drain_writes()` tuple and each little-endian i64 record in `drain_packed()`.
  Host and DMA writes report -1. Both bus writes of an INC share a PC. The default
  keeps triples and allocates no PC log. `drain_rows()` always returns triples.
- **Data reads.** On the native backend, `NativeSid(model, source=True)` appends both
  the instruction PC and the most recent CPU data-load address to each write. Fetches,
  stack traffic and dummy reads leave the address unchanged. Host and DMA writes and
  writes before the first load report -1. `machine.clear_last_load()` starts a fresh
  interval, for example after boot. Draining the logs preserves the address.
- **One chip per SID, at caller-given bases.** `Machine(sids={0xD400: NativeSid("6581"),
  0xD420: NativeSid("8580"), 0xDE00: NativeSid("6581")})` places any number of them. The
  [interrupt host](sidhost.md) configures bases and models from a decoded
  PSID header. Each device answers the 32 bytes at its base. The `$D400` device also answers
  the rest of `$D400-$D7FF` that no other device takes, as libsidplayfp's `ExtraSidBank`
  maps them (`sid.sid_at`, `sid.sid_addresses`). An extra SID at `$D420` answers only
  `$D420-$D43F`, so `$D520` is the `$D400` chip's mirror. A SID at `$DE00` answers
  `$DE00-$DE1F`, and the rest of that page is open bus.
- **Clocked lazily.** Writes queue (`pending`) until a read of `$19-$1C` needs the chip at
  a cycle. The chip then takes them at their cycles and runs on to the read. A tune that
  never reads a SID's readable registers only queues writes. Every 65536 queued writes are
  clocked in at once, so memory stays bounded. The chip powers on at cycle 0 of the
  machine's clock, as pysidtracker's `SidReads` does. A write or a read earlier than the
  chip's cycle lands on it, as in `SidReads`.
- **What is clocked.** libresidfp's `clockSilent` steps the three waveform generators and
  voice 3's envelope. That is everything a register read can see. OSC3 depends on voice 3's
  waveform generator, which takes sync and ring modulation from voice 2, which takes sync
  from voice 1. ENV3 is voice 3's envelope. `clock` (audio) and `clockSilent` call the
  waveform generators' `output` (noise write-back, OSC3 latch, floating output) for all
  three voices every cycle, so the generators' state is the same either way. The other two
  envelopes and the filter are never read.
- **Agreement with `SidReads`.** Every read equals pysidtracker's `emu.SidReads` (pylibresidfp
  `SID.serve`), value for value at the same cycles, for the readable registers and for the
  bus value of the others. `tests/test_sid_chip.py` checks:
  - random write/read schedules, with late writes;
  - every waveform, ring and sync combination swept through all 4096 table indices;
  - envelope sweeps;
  - three SIDs of mixed models in a `Machine` and in `flat_mpu`;
  - each of the above on both chip models, natively and in the pure-Python twin.

  `tools/sid_crosscheck.py --hvsc ROOT -n N` replays the write logs of HVSC sidtrace
  captures on both models, reading `$1B`, `$1C` and `$1D` around the writes. It checks
  each read against an independent queue driving `pylibresidfp.SID.serve`.
- **The pure-Python twin.** `PyNativeSid(model)` answers the same reads through pylibresidfp
  (`sid.ResidChip`, the `sid` extra).
- **`flat_mpu(..., sids=)`** and `cpu.wire_sids(mpu, mem, sids)` route a flat MPU's SID
  accesses, at `access_cycle`, to the same devices while I/O is banked in.

### How reSIDfp is bound

libresidfp is compiled into the native core (`crates/moses-core/build.rs`). Its sources and
patches come from pylibresidfp, a git submodule pinned at the release pysidtracker uses
(`crates/moses-core/pylibresidfp`, v0.6.1, libresidfp v1.2.3). The build copies
libresidfp's `src`, applies pylibresidfp's patches with `patch -p1`, and configures the two
generated headers as its CMake does. It compiles with the same flags (`-O3 -DNDEBUG
-ffast-math -fno-unsafe-math-optimizations -ftree-loop-vectorize`, C++20).
`csrc/chip.cpp` is a small C ABI over one `reSIDfp::SID`: write, read, `clockSilent`, a copy
through `State` save and restore, and the canonical bytes.

Why this binding:

- **Speed and no Python on the hot path.** The machine's SID read, and a jennings device
  read inside a proof, call the chip directly, with no GIL.
- **The same reSIDfp as `SidReads`.** The same sources, patches (deterministic rounding
  among them) and flags as pylibresidfp, which the agreement tests check. Pylibresidfp's
  own extension has no C ABI to link against, and its pybind11 classes cannot be called
  from Rust.
- **Nothing re-implemented.** Every chip behaviour is libresidfp's own code.

libresidfp is GPL-2.0-or-later. The native wheels contain it and are distributed under
GPL-2.0-or-later with its licence text (`tools/native_license.py` sets their metadata before
`maturin build`); the vagrant-moses sources stay Apache-2.0.

## Canonical device state

Each chip exposes, as fixed-length bytes, everything that can affect a later read of a
non-input register or a later stolen cycle. The chips are brought to the cycle `t` first,
as a CPU access on `t` would. Every phase is held relative to `t` and never as an absolute
cycle, so two instances with equal bytes at `t1` and `t2` behave the same at `t1 + d` and
`t2 + d`. `C64.canon_to` gives them, and the device's `canon` passes them on. Bringing a
chip to `t` is what a CPU access does, so asking for the state does not change what later
reads give. The tests check this by asking at every seventh access of a replayed run.

- **VIC-II.** The 64 registers, the sprite DMA state (`exp_flop`, `dma`, `mc_base`, `mc`),
  the IRQ flags and mask, `yscroll`, the beam's line and line cycle, the badline latches
  (`bad_lines_enabled`, `bad_line`), the raster compare condition, `vblanking`, BA, and the
  VIC's pending events (`E_VIC`, `E_BADLINE`, `E_EDGE`) relative to now, in firing order.
  This is complete because it is every field of libsidplayfp's `MOS656X` that the port
  keeps, plus its slice of the scheduler. The fixed geometry (PAL or NTSC) is a leading byte.
- **CIA.** The SDR, CRA and CRB registers, and per timer: the counter, latch, pipeline state,
  last control and PB toggle (each timer is synced first, so its skip is spent). Then the
  ICR mask, IDR and its temporary copy, the scheduled and asserted flags, and how recently
  the ICR was last read or written (clamped at 2). Libsidplayfp compares those times only
  with the next cycle, so 0, 1 and "older" are all that matter. Last come the CIA's nine
  events relative to now, in firing order. CIA 2 adds its port registers, because its ports
  read as unconnected and so are deterministic. The latch copies in registers 4-7 and the
  ICR register byte are never read back, so they are left out. TOD, CIA 1's ports and the
  held keys are inputs.
- **SID.** The model, the bus value and its time left (`0, 0` once decayed). With a chip,
  add:
  - libresidfp's waveform generator state for all three voices (every field `State`
    saves: accumulator, frequency, pulse width, noise shift register and its latch,
    pipeline and reset counter, the masks, outputs, OSC3, triangle/saw pipeline, floating
    output time to live, waveform, test, sync, MSB rise);
  - voice 3's envelope (every field `State` saves);
  - the cycles to the next voice sync;
  - the paddle values.

  That is `State`'s digital section without the envelopes of voices 1 and 2, which no read
  sees and `clockSilent` never steps. The filter is left out for the same reason. Queued
  writes are clocked in to `t` first, so the bytes do not depend on when the chip last ran.
- **Colour RAM.** Its 1024 nibbles, two per byte.

These are the bytes of a chip whose timing the calls have seen. Until they have, a part
gives fewer, below.

### What the calls have seen of the timing

A read is *timed* when its value can depend on the cycle it is made on (`device::timed`,
refined by `C64::reads_time`):

- VIC-II `$D011` (raster bit 8), `$D012` and `$D019`;
- a CIA's timers, ICR, TOD, its port B while a timer drives PB6 or PB7, and its control
  registers unless the last write to one found one-shot mode off and left it off (only a
  one-shot underflow clears the start bit, and the mode's pipeline lags a write by a cycle);
- every SID register but the paddles (inputs): `$1B` and `$1C` follow the oscillator and
  envelope, and every other register reads the bus value, which decays with time.

Every other register reads back what was written (the VIC's other registers, colour RAM, a
CIA's port A, direction registers and SDR).

The device keeps sticky flags, `device::Seen`, that lead the VIC part's bytes:

- `timed`: play read a timed register (not a dummy read), or host code the device runs read
  one outside the instructions it was told are quiet, or took an interrupt other than a
  single IRQ at a `JMP *`;
- per CIA, whether its timed registers were so read, and whether its ICR mask was ever set;
- per SID, whether `$1B`/`$1C` were read, and whether only its bus was;
- per control register, whether its last write was steady, as above.

Each part's bytes are:

| part | timing seen | timing unseen |
| --- | --- | --- |
| VIC-II | `Seen`, then all of the above | `Seen`, the model, the registers as written (`$19` left out) and the interrupt mask |
| CIA *i* | all, when `timed` and CIA *i* was read or armed | its ports' registers (CIA 2), SDR, CRA and CRB as written, both latches and the ICR mask |
| SID *k* | all, when `timed` and `$1B`/`$1C` were read | the model, plus the bus value and its time left when `timed` and its bus was read |
| colour RAM | all | all |

Unseen parts are zero-padded to their length. Why equal bytes at two entries `a < b`, both
after the flags last changed, still give the same run from `b` as from `a`:

1. **While `timed` is clear, no value the program sees depends on time.** Every value play
   reads is memory, registers, or an untimed register, which is a function of the bytes
   above. The host's code between calls (the driver: `RTI`, `JMP *`, the interrupt, the
   handler) reads memory, and its only timed reads are quiet: their values reach neither
   memory nor play's registers (sidplayfp's driver: `DEC $D019` writes its result back to
   the VIC; `LDA $DC0D` is followed by `PLA`). Time decides only how many `JMP *` it runs
   before the IRQ, and a `JMP *` changes nothing but the cycle. A second interrupt, an NMI,
   or an IRQ elsewhere could make its effects depend on time, so they set `timed`. So from
   equal memory, registers and bytes at `a` and `b`, every value read and written is the
   same, every address accessed is the same, and every flag stays clear for the same calls.
   When the run from `a` reached `b` without a timed read, the run from `b` reaches `2b - a`
   without one, by the same values, and so on for ever. Cycle counts differ only by stolen
   cycles and the idle loop, which no value sees.
2. **Once `timed` is set, a chip's timing matters only through what can reach a value.**
   The cycle every later read lands on now matters, and it depends on the VIC (stolen cycles)
   and on the interrupt source that schedules the calls: the VIC-II's full bytes are in, and
   so are those of every CIA whose mask was ever set, since an interrupt it raises changes
   when code runs. A CIA that never could interrupt and was never read has timers that no
   value and no cycle depends on. A SID's oscillators and envelope reach only `$1B`/`$1C`,
   and its bus only its other registers. The flags are sticky (`steady` aside, which is a
   function of the writes), so a chip left out at `a` and `b` was not read between them,
   and by point 1's induction it is not read after.
3. **The flags are in the bytes.** Equal bytes mean equal flags, so a state from before a
   flag was set never matches one from after.

The schedule's shape (latches, control and mask registers, the VIC's interrupt mask and
raster compare) stays in the unseen bytes, so equal states have the same interrupt sources.
A call's own cycles are the same from `a` and `b`, but while `timed` is clear its stolen
cycles may differ, which matters only to a `cycles` end. So the device takes the least
`max_cycles` of the proofs it is to be exact under (`Machine.device(max_cycles=)`;
`pysidtracker.psid` uses `MAX_CYCLES`, `flow_survey`'s). A call that enters on `T` and
returns on `R` ran at most `R - T` cycles of its own, and each read cycle waits less than a
line for RDY, so from any equal state it takes under `(R - T) * cycles_per_line`. When that
reaches `max_cycles`, `leave` sets `timed`. Every call between two matching unseen states is
then shorter than that, from either, and none can end `cycles` under a proof whose
`max_cycles` is at least the device's. Without `max_cycles` the device sees the timing from
the start, exact under any proof.

## External inputs

Reads that are not a function of the chips' state:

- CIA 1 ports A and B (`$DC00`, `$DC01` and mirrors): keyboard and joysticks;
- both CIAs' TOD registers (`$DC08-$DC0B`, `$DD08-$DD0B` and mirrors): TOD counts the mains,
  not φ2;
- the SID paddle registers (`$19`, `$1A` of each SID's addresses);
- the VIC-II light pen (`$D013`, `$D014` and mirrors);
- open bus (`$D400-$D7FF` and `$DE00-$DFFF` that no SID answers).

Everything else is a deterministic device. CIA 2's ports read as unconnected, as in
sidplayfp.

## Tape

The native machine has a datasette (`vagrant_moses.tape`, `crates/moses-core/src/tape.rs`);
the Python machine raises `NotImplementedError` for it.

```python
from vagrant_moses import tape

m.insert_tape(open("game.tap", "rb").read())   # or pulses: cycles between falling edges
m.tape_play()                                  # tape_record(), tape_stop()
m.tape_button, m.tape_position, m.tape_length, m.tape_motor
m.tape_forward()                              # hold FAST FORWARD at the end
m.tape_rewind()                               # hold REWIND at the start
m.tape_seek(0)                                # position the head, leave the keys alone
m.eject_tape()
m.insert_tape(tape.kernal_tape(prg, b"NAME"))  # a PRG as the KERNAL's SAVE writes it
m.insert_tape([]); m.tape_record()             # then SAVE; m.tape_written() logs the write line
```

**Pulses.** A tape is a list of pulses, each the cycles from one falling edge of the read
line to the next. Edge `k` falls once the tape has moved `pulses[0] + ... + pulses[k]`
cycles from its start (a pulse of 0 counts as 1). The tape moves only while the motor runs
and PLAY or RECORD is held; stopping either freezes the time left to the next edge, and
starting both again resumes it. An edge falling with PLAY held reaches CIA 1's FLAG at the
start of its cycle, before the chips' events of that cycle: ICR bit 4 is set for a read on
that cycle and, enabled, raises the IRQ as any CIA source does. With RECORD held the tape
moves past its pulses without reaching FLAG. Past the last pulse no edge falls.

**Positioning.** REWIND and FAST FORWARD move immediately to pulse zero or
`tape_length`, even with the motor off. The key stays down (`tape_button` is
`"rewind"` or `"forward"`) until another key is pressed. Winding generates no
FLAG edges. The model omits spool travel time and leaves the motor line under
CPU control.

`tape_seek(n)` positions the head at the start of zero-based pulse `n`. The
range includes `tape_length` for the end. Seeking preserves the keys, motor
and recording log. During playback the next edge is due after the full
duration of pulse `n`, even when seeking to the current pulse.

**The port.** `$01` bit 5 runs the motor while it is an output driven low or an input (the
C64's motor driver then pulls it low): `ddr & data & 0x20 == 0`. Bit 4 reads low while a key is held
and the bit is an input. Bit 3 is the write line, high when driven high or
not driven: `(~ddr | data) & 0x08`. A CPU store to `$00`/`$01` moves the lines on its write
cycle (a read-modify-write on its last), a host's `m[1] = v` on the machine's cycle, and
`tape_play` and the other keys act on the machine's cycle. A real datasette's motor takes
time to come up to speed and to stop; the model starts and stops the tape at once.

**Writing.** While RECORD is held and the motor runs, each change of the write line is
logged as `(cycle, level)`; `tape_written(take=False)` lists them and
`tape.written_pulses(edges)` gives the cycles between rising edges, where the KERNAL starts
each pulse, as pulses `insert_tape` takes back. The log does not change the tape.

**TAP images.** `tape.parse_tap` reads versions 0, 1 and 2 (`C64-TAPE-RAW`, or
`C16-TAPE-RAW` for the C16, the version at `$0C`, platform at `$0D` (C64, VIC-20, C16), video at `$0E`, the data length at `$10`, data
from `$14`; a length past the image's end is cut to it). A byte `n` is `8n` cycles. A zero
byte is, in version 0, an overflow of unspecified length, read as `tape.V0_OVERFLOW` (2048
cycles); in versions 1 and 2 the three bytes after it are a little-endian cycle count.
Version 2 (C16) stores half waves; `tape.read_tap` sums them in pairs into the full waves
whose falling edges FLAG sees (a lone last half wave stands alone). Durations are in the
platform's clock and are rescaled to the C64's (PAL, or NTSC with `ntsc=True`; `None`
follows the header) when the two differ; a C64 image read for its own video standard is
taken exactly. `tape.write_tap(durations, version)` writes an image; versions 1 and 2 keep
every duration exactly. The TAP and CRT layouts are
[retrochipformat](https://github.com/anarkiwi/retrochipformat)'s.

**KERNAL format.** `tape.kernal_tape(prg, name, kind, leader=..., data_leader=..., gap=...,
trailer=...)` lays out a header block and a data block, each as a leader of short pulses,
the block, a gap of 79 shorts, the block's repeat and a trailer of 78 shorts. A block is a
countdown (`$89`-`$81`, the repeat's `$09`-`$01`), the payload and its XOR checksum, then
the end-of-data marker (long, short). Each byte is a marker (long, medium), its eight bits
from the lowest (0 short-medium, 1 medium-short) and an odd-parity bit. Shorts, mediums and
longs are `$30`, `$42` and `$56` TAP units. The header's payload is the type (1
relocatable, 3 absolute), start, end and a 16-byte name, padded with spaces to 192 bytes.
The leader must outlast the KERNAL's wait after it starts the motor, about 4000 shorts.
`media.read_tap` lists the programs on a tape and `tapeaudio` reads recordings
([tap-files.md](tap-files.md)).

**Cost, clone and digest.** The next edge's cycle joins the scheduled inputs' (`Inputs`),
which the run loop already compares each cycle, so a machine without a tape, or with its
tape standing, runs as fast as before. `clone()` copies the datasette (pulses shared, the
position, the time to the next edge, the keys, the motor and write lines, the write log).
With a tape in, the canonical state ends with `TAPE` and the tape's bytes
([native.md](native.md#digest)). A machine with a tape is not a jennings device.

## The jennings device

`Machine.device(offset=0, entry=None)` (native machine) returns a `"jennings.device.v1"`
capsule. Its template is a copy of the machine's I/O chips (`moses_core::device::C64`): the
VIC-II, both CIAs, colour RAM and the SIDs over their shared scheduler. They answer accesses
through the machine's own `Sys::io_get` and `Sys::io_put`, so a device read is the machine's
read by construction.

- **Clock.** jennings' cycle `t` is machine cycle `t + offset`. An access on `t` runs the
  scheduler through the PHI1 half of that cycle and is made in its PHI2 half, as the
  machine's cycle loop does.
- **Parts**, in order: VIC-II (`$D000-$D3FF`), CIA 1, CIA 2, colour RAM, open bus (if any),
  then each SID's addresses. All are answered in banks `$E0`, the 6510 port values with I/O
  mapped. `deps` is 0: the chips meet only through the interrupt lines, which no read sees.
  `vagrant_moses.devices.Device` reads the layout and drives instances through the same C
  ABI.
- **Stealing.** The VIC-II is the stealing part.
  - Its controls are `$D011`, `$D015`, `$D017` and the sprite Y registers, with mirrors.
  - `ready(t)` runs to the first cycle with BA high.
  - `busy(t)` simulates the chips on a scratch copy for four frames. It gives the first
    cycle with BA low, or never when there is none and the VIC's whole canonical state two
    frames on equals that three frames on (the pattern then repeats for ever). Otherwise it
    gives the horizon.
  - `steal_bound(n)`, from the template's state with no control written, is `n` times the
    longest BA-low run when that state repeats. Each read waits at most one run. Otherwise
    it is the global bound `(cycles_per_line - 1) * n`: one read cycle per line, line cycle
    10, is always free. An `entry` that writes a control also gets the global bound.
- **Entry and leave.** `entry` lists the host's accesses before each call's entry as
  `(dt, addr, act)` (`dt <= 0`), applied at those cycles when the call is entered. `act` is
  `None` for a read, a byte for a write, or `"inc"`, `"dec"`, `"asl"` or `"lsr"` for a 6510
  read-modify-write: the read, the old value written back a cycle later, the new one a cycle
  after that. `leave` is the host's code after each return, as `(kinds, ops)`. `kinds` holds
  one `R` or `W` per bus cycle from the return, and `ops` are the device accesses among
  them, `dt` being a cycle's index. On `leave(t)` the code runs from `t`: each read cycle
  waits for RDY, as the 6510's do, so the driver's acknowledge after play lands where the
  machine's does even when the VIC steals cycles.
- **Driver.** `driver=(ret, play, (a, x, y, sp, p))`, with `quiet` the driver's
  instructions whose device reads reach neither memory nor play's registers, replaces `entry` and `leave`: the
  device keeps a fork of the machine's CPU, and `leave(t, mem)` runs the host's own driver
  on it, from `ret` (where play's `RTS` returns) with play's entry registers (`sp` after the
  `RTS`) to the next fetch at `play`. The run's RAM and 6510 port are the proof's memory
  `mem`: it reads the driver's code, stack and vectors there and writes its pushes and
  stores back (`JN_WRITES_MEMORY`), so play's writes to them count. The CPU is the machine's
  cycle loop, so the driver's accesses, its RDY stalls, the interrupt's recognition and the
  handler up to the call land where the machine's do. `next_entry(t)` gives that fetch's
  cycle, the next call's entry, or `u64::MAX` when none comes within 2^21 cycles.
  `entry_regs(t)` gives the A, X, Y and P the driver left at that fetch (the first call's
  are the device's own), so flags from the handler's reads (`LDA $DC0D`) and the
  interrupted code's pushed P are the machine's. The VIC-II and both CIAs are marked
  `JN_SCHEDULES`: each can raise the interrupt that schedules a call (the VIC's raster IRQ
  drives sidplayfp's VBI songs, CIA 1's timer its CIA songs, CIA 2's NMI any song that arms
  it). The VIC-II is relevant from the start anyway, since it steals. Their bytes hold
  timing only once the calls have seen it (above).
- **Save and load** cover the scheduler, VIC-II, CIAs, interrupt lines, colour RAM, the
  open-bus seed, the timing flags, the call's entry cycle and each SID: its bus value, the last value of each register, and its chip
  (queued writes clocked in to the last one's cycle, then `State`, then the chip's cycle).

`tests/test_devices.py` runs a program over the VIC-II, both CIAs, colour RAM, open bus and
two SIDs on the Python machine, then replays its I/O accesses on the device. Every read
equals the machine's, and every read lands where `ready` says RDY is high. The tests also
check that:
- `busy` matches a cycle-by-cycle walk;
- canonical states repeat a frame later under a frame-period timer and differ a cycle later;
- until a timed read, canonical states leave out the beam, the timers and the SID chips,
  and each flag is set by the reads and writes above;
- a driver's quiet reads and `JMP *` idle leave `timed` clear, and an idle loop that writes
  memory or a read outside `quiet` sets it;
- a call long enough that stolen cycles could take it to `max_cycles` sets `timed`, and a
  device without `max_cycles` has it set from the start;
- save and load resume exactly;
- `steal_bound` is 0 with the screen off.

## Proofs against the machine

`tools/device_proofs.py` checks, on real tunes, that a proof's device accesses are the
machine's (needs pysidtracker and jennings with devices). It, `tools/canon_repeat.py` and
`tools/orbit_sets.py` also need deity-informant-evidence (the `freerun` extra).

1. Each tune boots under pysidtracker's `InterruptHost` (sidplayfp's PSID driver,
   interrupts live) on the Python machine. The run logs every I/O access with its cycle and
   instruction, and the cycles play is entered and returns on each call.
2. The device is the native machine's I/O chips at play's first entry, with its driver
   (`driver`): the CPU runs sidplayfp's driver between calls and schedules each entry,
   with its registers. `tools/schedule_check.py` checks both, call by call, against the
   reference run.
3. deity-informant-evidence's orbit (`deity_informant_evidence.native.mpu_of(mpu).orbit`) runs the calls from play's first state. It does so twice:
   with the device behind a logging Python wrapper, and with the capsule directly.
4. Every access the proof makes to the device must equal play's on the machine, cycle and
   value, and the two proofs must agree.

`--survey g10k.jsonl --players players.tsv --per N` samples tunes of each player a survey
found reading I/O, and of the other oscillator 3 and envelope 3 readers.

pysidtracker's `psid` module gives a PSID's state and machine for jennings
(`flow_survey --states pysidtracker.psid:psid_states --machine pysidtracker.psid:psid_machine`):
the run of step 1, the device of step 2, the driver's entry registers and its page
(pysidtracker docs/psid.md).
`driver_quiet(image)` gives the driver's quiet instructions (`DEC $D019` and the
`LDA $DC0D` before `PLA` at `irqret`), checked against the driver's code, which `driven`
passes as `quiet`. `tools/canon_repeat.py` runs a tune's closure recording each part's bytes
at every entry and again with each part's bytes held constant, to name the bytes that keep
it from repeating. `tools/orbit_sets.py` runs each tune's plain orbit and records digests of
its access and edge sets, so two builds' runs compare set for set (`--compare`).

## Cartridges

`vagrant_moses.cartridge` reads and writes CCS64 CRT images: `read_crt(data)` gives a
`Cartridge(hw_type, exrom, game, name, chips, version, subtype)` whose `chips` are
`Chip(kind, bank, addr, data)` (`kind` `ROM`, `RAM`, `FLASH` or `EEPROM`; a RAM chip carries no
bytes), `write_crt(cart)` the image (`CrtError`, a `ValueError`, for a damaged one). EXROM and
GAME are as the header sets them: `0` active (low).

Use `cartridge.chip_at(addr, port, mapping=None)` for a CPU read without a
machine. Pass the effective `$01` value and either a packed trace mapping or
the result of `cartridge.mapping(value)`. The explicit port takes precedence.
In a decoded `Mapping`, `exrom` and `game` are true for asserted (low) lines.
The result is `(chip, bank)`. The chip is `roml` or `romh` with the selected
bank, `cart_ram` with bank zero, or `ram`, `port`, `basic`, `kernal`, `chargen`,
`io` or `open` with bank `None`. The PLA selects I/O as a window. Decoding the
device at I/O1 or I/O2 also needs the cartridge hardware type.

`cartridge.chips_at(addr, mapping)` is the same lookup over arrays on a native build:
the uint8 index in `machine.ACCESS_CHIPS` of the chip each read reaches, for the `pc` or
`addr` and `mapping` columns of recorded rows. As in the `chip` column of
`Machine.access_array`, the I/O window resolves to its device and cartridge RAM is `roml`.

```python
rows = m.history_array()
from_ram = cartridge.chips_at(rows["pc"], rows["mapping"]) == ACCESS_CHIPS.index("ram")
```

The CPU read tables are in [The C64 PLA Dissected, Appendix A](https://skoe.de/docs/c64-dissected/pla/c64_pla_dissected_a4ss.pdf#page=58).

On the native machine (the Python machine raises `NotImplementedError`):

| Call | |
| --- | --- |
| `m.attach_cartridge(crt)` | CRT bytes or a `Cartridge` on the expansion port, mapped now; replaces one attached |
| `m.detach_cartridge()` | the port empty again |
| `m.cartridge_freeze()` | press the freeze button now (`ValueError` without a cartridge that has one) |
| `m.cart_state()` | `None` without a cartridge, else a dict below |
| `m.cart_bank(kind, bank)` | the bytes of bank `bank` of `"roml"` or `"romh"`, or the cartridge's `"ram"` (bank 0) |

`cart_state()`: `hw_type`; `bank` (the bank both windows show) of `banks`; `mode` (`"off"`,
`"8k"`, `"16k"`, `"ultimax"`) and the `exrom`/`game` line levels behind it (0 low); `enabled`
(Action Replay: the register still answers; Magic Desk: the ROM is mapped); `ram` (Action
Replay RAM mapped at ROML and I/O2) and `ram_size`; `freezing` (the freeze button pressed, the
takeover still to come) and `nmi` (the cartridge holds NMI); `reg` and `ctrl`, the last
`$DE00` and EasyFlash `$DE02` writes.

The PLA maps the cartridge from the port's LORAM/HIRAM/CHAREN and the lines: 8K puts ROML at
`$8000-$9FFF` with LORAM and HIRAM; 16K adds ROMH at `$A000-$BFFF` with HIRAM, hides BASIC
and requires HIRAM for character ROM. I/O requires CHAREN and either LORAM or HIRAM.
Ultimax maps RAM at `$0000-$0FFF`, ROML at
`$8000`, I/O at `$D000` and ROMH at `$E000-$FFFF` whatever the port says, the other pages
unconnected. Reads map through it at every access, so a register write, which lands on the
write's own bus cycle, maps the access after it. A write under ROML or ROMH reaches the RAM
below outside Ultimax; in Ultimax a write to an unconnected page or the ROM goes nowhere, and
one to ROML reaches only the cartridge's RAM when mapped.

| Type | `hw_type` | Banks and registers |
| --- | --- | --- |
| Normal | 0 | 8K, 16K or Ultimax from the header's lines; no registers. A 16 KiB chip at `$8000` is ROML and ROMH; a chip at `$A000`, `$E000` or `$F000` is ROMH; a 4 KiB chip repeats through its 8 KiB window |
| Action Replay | 1 | 32 KiB as four 8 KiB banks, both windows showing the bank; 8 KiB RAM. `$DE00` (write): bit 0 GAME low, bit 1 EXROM high, bit 2 disables the register until reset or freeze, bits 3-4 the bank, bit 5 the RAM at ROML and I/O2, bit 6 releases NMI; `%xx1xxx10` (RAM, EXROM and GAME high) is taken as 8K. I/O2 reads the RAM's or the bank's last page; writes reach the RAM when mapped. Starts in 8K, bank 0 |
| Ocean type 1 | 5 | up to 64 banks placed by bank number whatever their load address, both windows showing `$DE00 & $3F`; 16K, 8K for a 512 KiB image |
| Magic Desk | 19 | up to 128 banks in 8K at `$8000`; `$DE00` bits 0-6 the bank, bit 7 takes the cartridge off (BASIC and RAM back) |
| EasyFlash | 32 | 64 banks of ROML and of ROMH; `$DE00` (A1 low) the bank (`& $3F`), `$DE02` (A1 high) the mode, the boot jumper set: bit 2 clear: Ultimax, or 16K with bit 1; bit 2 set: bits 1/0 EXROM/GAME active (`$04` off, `$05` Ultimax, `$06` 8K, `$07` 16K). 256 bytes of RAM at `$DF00-$DFFF`. Starts in Ultimax, bank 0 |

Bank numbers above the image's banks wrap modulo its bank count (rounded up to a power of two,
missing banks reading `$FF`).

**The freezer.** `cartridge_freeze()` holds the NMI line (an edge unless CIA 2 or RESTORE
already holds it), and re-enables a disabled register. The cartridge counts the three
consecutive write cycles only an interrupt sequence makes (its pushes) and then maps itself:
Ultimax, bank 0, RAM at ROML, so the vector fetch reads `$FFFA` from ROMH. It keeps NMI held,
so neither RESTORE nor CIA 2 can interrupt the handler, until a `$DE00` write with bit 6; the
handler returns through RAM, as its own register write unmaps the ROM it runs in.

**Watchpoints, stops and state.** A hit's `chip` is `"roml"` or `"romh"` for an access
reaching the cartridge's windows and `"open"` for an unconnected Ultimax page; I/O1 and I/O2
are `"io1"`, `"io2"`. `Stop.bank` is the cartridge bank the access reached (a ROML or ROMH
hit), or the bank the breakpoint's pc lies in; `None` otherwise. `m.pages` is `None` for the
cartridge's pages. The cartridge's state (registers, lines, the bank, its RAM, NMI held and
the ROM's hash) is in `clone()` and the digest ([native.md](native.md#digest)); the ROM is
shared between clones. `reset()` puts the cartridge in its start state, its RAM kept.

**Limits.** Flash and EEPROM writes are not modelled (EasyFlash ROM reads only; writes in
Ultimax to the ROM go nowhere); the EasyFlash boot jumper is always in its boot position, and
its `$DE00`/`$DE02` and the Action Replay's `$DE00` read as open bus without changing the
register. Unconnected Ultimax pages read `$FF` rather than the VIC-II's last fetch, and the
VIC-II's own Ultimax view (ROMH at `$3000` of each bank) is not modelled. An REU at `$DF00`
answers I/O2 before the cartridge. The SMC recorder, the copy provenance's `"ram"` view and
the segment profiler's entry bits key on the port's banking alone, and the jennings device
leaves the cartridge out.

### Named keyboard chords

`machine.schedule_inputs(inputs.chord_events(["SHIFT", "A"], start, hold))`
holds both keys for `hold` cycles beginning at cycle `start`.
Key names, aliases and the unshifted and shifted PETSCII codes come from
`vice_driver.keys.MATRIX`. RESTORE is a separate input line.

### Native DMA trace

Use `machine.reu.trace(limit)` to retain up to `limit` bus transfers between
calls to `machine.reu.transfers()`. Each take returns the ordered records and
the number dropped, then empties both. A record contains the cycle, operation
(`TO_REU`, `FROM_REU`, `SWAP`, `VERIFY`), C64 address, expansion address
after DRAM wrapping, whether the C64 bus was written, and the bus byte.
A swap reports both directions. Call `trace(0)` to disable and discard the log.
Tracing leaves the machine digest unchanged.
