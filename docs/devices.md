# Devices

The machine's I/O chips as deterministic devices: the SID through libresidfp, the state of
each chip that any later read or stolen cycle can depend on (as canonical bytes), the
external inputs, and the whole I/O page as a device for jennings' proofs
(`jennings.device.v1`, jennings' `docs/devices.md`).

## The SID

`NativeSid(model)` (no `on_read`) answers `$19-$1C` from a libresidfp chip of `model`
(`"6581"` or `"8580"`) inside the native core; every other register is the decaying bus
value ([native.md](native.md#nativesid)).

- **One chip per SID, at caller-given bases.** `Machine(sids={0xD400: NativeSid("6581"),
  0xD420: NativeSid("8580"), 0xDE00: NativeSid("6581")})` places any number of them. The
  host passes the bases and models from the PSID header, since vagrant-moses knows no
  SID files. Each device answers the 32 bytes at its base. The `$D400` device also answers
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
  captures on both models, reading `$1B`, `$1C` and `$1D` around the writes. It uses
  `SidReads` when pysidtracker is installed, and a line-for-line copy of it otherwise.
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

pysidtracker could replace `SidReads` with `NativeSid(model)` (or `PyNativeSid(model)`):
- `irqhost._chip` would become a plain `NativeSid(model)`, since the machine needs no
  `on_read`;
- `emu.boot` could pass `sids={0xD400: NativeSid(model)}` to `flat_mpu` instead of
  subscribing its own callbacks.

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
`vagrant_moses.psid` uses `MAX_CYCLES`, `flow_survey`'s). A call that enters on `T` and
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
machine's (needs pysidtracker and jennings with devices).

1. Each tune boots under pysidtracker's `InterruptHost` (sidplayfp's PSID driver,
   interrupts live) on the Python machine. The run logs every I/O access with its cycle and
   instruction, and the cycles play is entered and returns on each call.
2. The device is the native machine's I/O chips at play's first entry, with its driver
   (`driver`): the CPU runs sidplayfp's driver between calls and schedules each entry,
   with its registers. `tools/schedule_check.py` checks both, call by call, against the
   reference run.
3. awhbitahl's orbit (`awhbitahl.native.mpu_of(mpu).orbit`) runs the calls from play's first state. It does so twice:
   with the device behind a logging Python wrapper, and with the capsule directly.
4. Every access the proof makes to the device must equal play's on the machine, cycle and
   value, and the two proofs must agree.

`--survey g10k.jsonl --players players.tsv --per N` samples tunes of each player a survey
found reading I/O, and of the other oscillator 3 and envelope 3 readers.

`vagrant_moses.psid` (the `psid` extra) gives a PSID's state and machine for jennings:
`flow_survey --states vagrant_moses.psid:psid_states --machine vagrant_moses.psid:psid_machine`.
Both run the PSID's first song under the driver as in step 1 to its second entry, and share
that run. `psid_states` gives a `NativeMPU` with the RAM and registers at play's first entry
(the stack pointer keeps play's frame clear of the driver's); `psid_machine` gives the device
of step 2, whose `next_entry` schedules every call and whose `entry_regs` gives each call's
registers. `psid_play_p(psid, song)` gives the P the driver enters play with, for a lift's
`CGEN_PLAY_P`. `reference` and `driven` are the run of step 1 and the device of step 2.
`driver_span(image)` is where pysidtracker places sidplayfp's driver: the start of the page
sidplayfp reserves for it (the PSID v2 header's relocation page, else the first page clear of
the tune and BASIC ROM), which the tune is not to use. The driver is 197 bytes on every
layout, so `driver_free(image)`, the rest of that page, is 59 bytes neither the driver nor
the tune writes, room for an entry stub. `psid_entry_regs(psid, song, calls=3000)` gives the
A, X, Y and P the driver enters play with, checked equal at each of the first `calls` entries
(a `ValueError` names the values where they vary); `entry_run` is that run. An entry is a
fetch at play reached by the driver's `JSR play` (`driver_call`); the tune's own calls or
jumps to play (from init, or within play) are not entries, here and in `reference`.
`tools/entry_regs_survey.py` checks it over a list of PSIDs' first songs, and whether the
driver's page changed over the calls. It refuses a song whose driver entries differ, such as
one whose play lets the driver's IRQ in while it runs, so the nested call enters with play's
X, Y and P (`MUSICIANS/T/Turner_Steve/Magnetron.sid`, once in 3000 calls). Such a song needs
a proof that takes each register as one of the values it enters with rather than a constant.
It also refuses one whose driver stops calling play, such as a play that never returns
(`GAMES/S-Z/West.sid` after 1235 calls, `GAMES/S-Z/Wizards_Lair.sid` after 2857). That needs
the song's end found, and the proof limited to the calls before it.
`driver_quiet(image)` gives the driver's quiet instructions (`DEC $D019` and the
`LDA $DC0D` before `PLA` at `irqret`), checked against the driver's code, which `driven`
passes as `quiet`. `tools/canon_repeat.py` runs a tune's closure recording each part's bytes
at every entry and again with each part's bytes held constant, to name the bytes that keep
it from repeating. `tools/orbit_sets.py` runs each tune's plain orbit and records digests of
its access and edge sets, so two builds' runs compare set for set (`--compare`).
