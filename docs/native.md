# Native machine

`vagrant_moses._core.Machine` is the cycle-exact C64 of `vagrant_moses.machine.Machine`
ported to Rust. The pure-Python `Machine`, stepping the deity-informant-6502 P-Code MPU on its own
bus, stays as the reference; `Machine(...,
backend="native"|"python")` picks one, native when `_core` imports and the class is
`Machine` itself (a subclass that overrides `_decode` stays Python).

## Layout

| Path | Role |
|---|---|
| `crates/moses-core` | Pure Rust: scheduler, bus, CIA, VIC-II, REU, interrupt lines, the cycle loop, the `NativeSid` log and bus-value model (`sid.rs`), the libresidfp chip (`residfp.rs`, `csrc/chip.cpp`, built from the `pylibresidfp` submodule by `build.rs`) and the jennings device (`device.rs`). No PyO3. |
| `crates/moses-py` | PyO3 extension `vagrant_moses._core`: `Machine`, `Memory`, `Registers`, `Chip`, `NativeSid`. |
| `tools/build_native.sh` | Build the extension next to the package for in-tree runs. |
| `tools/diff_machines.py` | Differential run of random programs on both backends. |
| `tools/harte_cycles.py` | Bus cycles of every opcode against SingleStepTests 6502 cases (`docs/c64.md`, Bus cycles). |
| `tools/bench_machine.py` | Playroutine-shaped and SID-write-heavy benchmark of both backends, with no SID, a Python device or a `NativeSid`. |
| `tools/thread_machines.py` | N machines on N threads against one (`--sid` for `NativeSid`). |
| `tools/bench_forks.py` | `run_forks` forks/s and emulated frames/s by thread count. |
| `tools/segment_profile.py` | The [segment profile](#segment-profile) of a `run_forks` workload and the profiler's overhead. |
| `src/vagrant_moses/sid.py` | `PyNativeSid`, the pure-Python `NativeSid` the Python machine uses. |

`moses-core` runs the 6510 on `jennings-core` (`Cpu::step` over a `Bus` implementation);
it holds no CPU semantics. `jennings-core` is not on crates.io, so it is a git dependency
pinned in both crates' `Cargo.toml` to a jennings release tag.

The native build uses `git submodule update --init --recursive`. For source
archives missing submodules, set `PYLIBRESIDFP_SOURCE` to the absolute path
of a clean recursive checkout of the pinned `crates/moses-core/pylibresidfp`
revision. Update the fallback revision in `build.rs` when changing that pin.

## Semantics

Everything is a transcription of the Python modules: `eventsched` (events are indices,
the queue is a stable sorted array), `bus`, `vicii`, `cia`, `reu` and `machine` (opcode layouts
are passed in from `Machine.LAYOUTS`, so there is one table). VIC, CIA and the scheduler
never call Python. SID devices (`read(cycle, reg)`, `write(cycle, reg, value)`) and
`on_event(cycle, name)` are called with the GIL re-acquired at those events only, after
the events buffered so far, so interleaving with SID writes is preserved. Without
`on_event`, events collect natively and `machine.events` lists them. `on_io(addr, value,
write)`, when given, is called the same way at each I/O access the CPU or a DMA makes (the
stream the trace logs, unwindowed); unset, it costs a branch.

The machine, `NativeSid` and the views (`ram`, `mpu`, chips, `reu`) take part in Python's
cyclic GC: they visit the devices, callbacks and hooks they hold, and a machine clears its
hooks and views to break a cycle, so a machine whose hooks reach back to their owner is
collected. A numpy array over a view is not visited (numpy arrays are not GC containers): an
owner holding one and handing the machine a hook bound to itself is a cycle the GC cannot
see, so such a hook holds its owner weakly.

The chip views (`machine.vic`, `cia1`, `cia2`) read the registers, `raster_y`,
`line_cycle`, `irq_flags`, `irq_mask`, `timer(n)` and `icr_mask`, and carry the `seed_*`
setters; `keymatrix`, `set_key` and `release_all` live on the machine. They behave as the
Python machine's (`docs/c64.md`, Keyboard matrix and chip-state seeding); a CIA call on the
native VIC view, or the reverse, raises `ValueError` (the Python chips lack the method).

## NativeSid

`NativeSid(model, on_read=None, rows=True)` (`"6581"` or `"8580"`) in `Machine(sids={io_base: dev})` keeps a
SID's traffic out of Python. Without `on_read` its chip is native: libresidfp, clocked lazily
([devices.md](devices.md#the-sid)); with one, the chip stays in Python, behind `on_read`.

- `write(cycle, reg, value)` is logged natively. `drain_writes()` returns every write since
  the last drain as `(cycle, reg, value)`; `drain_rows()` returns those that changed
  their register, as `sidtrace` logs them (a write of the value `last[reg]` already holds is
  omitted; `last` starts as `bytes(32)`; with `rows=False` none are kept). Both clear;
  `drain_packed()` is `drain_writes()` as little-endian `i64` triples. Registers are the 5-bit offset, so the
  `$D400-$D7FF` mirrors land on the same log.
- With no `on_read`, a read of `$19-$1C` is the native chip's; `chip` says which, `pending`
  counts the writes it has queued and `state_bytes(cycle)` is its canonical state.
- With `on_read`, a read of `$19-$1C` calls `on_read(cycle, reg)` with the GIL re-acquired, after the events
  buffered so far. The callback drains the log into its chip, clocks it to `cycle` and
  returns the byte; the byte also drives the bus value.
- A monitor read without side effects (`EmuMon.mem_get`, `MEM_GET`) returns what a read
  would at that cycle. It clocks the native chip up to the machine's cycle, as `digest`
  does, so `pending` falls to 0; later reads, digests, saved states and clones are the
  same as without it.
- Any other read (`$00-$18`, `$1D-$1F`) is the bus value, with no Python call. The rule is
  libresidfp's (`SID.cpp`, `SID.h`): a write or a readable-register read sets the value and
  a time to live of `0x1D00` cycles (6581) or `0xA2000` (8580); reading any other register
  halves the time left; the value reads 0 once the time has run out. The deadline is aged
  to the access cycle, not by clocking a chip.
- The pending-write queue is the machine's: an RMW instruction's dummy write precedes its
  final write in the log, as for a Python device.

The native machine reads and writes the state without a lock. While `run` is going, the
machine claims each `NativeSid` it holds; another thread touching one gets `RuntimeError`, as
for the machine itself, and `on_read` (on the running thread) may call its methods. The GIL
is retaken for a `NativeSid` only inside `on_read`, so machines whose chips are never asked
run in parallel. The Python machine takes the same object, and `vagrant_moses.sid.PyNativeSid`
is the equivalent for builds without `_core`; `vagrant_moses.machine.NativeSid` is whichever
applies.

`run(limit)` releases the GIL. While it runs, other threads get `RuntimeError` from any
attribute access; independent machines run in parallel.

## Clone

`clone()` forks the machine: the copy, run for any number of cycles, behaves exactly as the
original run for the same cycles. `Core::fork` copies everything the core models (the CPU,
RAM, banking, colour RAM, VIC-II, both CIAs, interrupt lines, scheduler, pending I/O
writes, open-bus seed, last read, REU, collected events) as plain Rust values; the opcode
layouts are shared. Nothing goes through Python, so a fork is a few memory copies (the
64 KiB RAM and 1 KiB colour RAM, plus the REU's RAM and the events collected so far).

The BASIC, CHARGEN and KERNAL images are shared between a machine and its forks (`Arc`) and
copied on write: a ROM view (`machine.pages`) unshares the image it is taken of before handing
out its memory and pins the machine, whose later forks then copy the images rather than share
them, so a write through a view the caller holds never reaches another machine. RAM is copied:
`machine.ram` is one contiguous zero-copy buffer, which sharing pages would break.

- Each `NativeSid` is copied into a new `NativeSid` with the same bus value, `last` and
  `on_read`, and empty write logs; a Python SID device object is shared by both machines.
- The clone has no `on_event` sink (its events collect in `events`, which starts as a copy
  of the original's), no `on_io`, no trap, decode or port hook, no
  [watchpoints](#watchpoints), and fresh views.
- An armed [copy provenance](#copy-provenance) recorder is copied with its origins and log.
- An armed [call-stack profiler](#call-stack-profile) is copied with its counts and shadow
  stack.
- A [segment profiler](#segment-profile) is armed on the clone afresh, with the same
  boundaries and nothing recorded.
- Drives on the serial bus are copied with it, each with its disk, and run apart from the
  original's ([drives.md](drives.md)).
- A tape in the datasette is copied with its position, keys and write log
  ([devices.md](devices.md#tape)).
- It is refused with `RuntimeError` while the machine runs (also from its own hooks or
  sink) or while the SMC recorder is armed.

A clone is idle and unclaimed, so clones run in parallel threads.

## Digest

`machine.digest()` is a 16-byte digest (little-endian `u128`) of the machine's whole state on
either backend, the same for the same state: machines with equal digests behave alike from
here on, and a difference in anything they model gives a different digest (but for hash
collisions). A clone digests equal to its original. It keys search forks: two forks reached
at different cycles in the same state digest equal. It is conservative: values the CPU's
cycle sequencer keeps from an earlier instruction (`dummy`, `taken`, `cross`) count, so two
machines that differ only there behave alike but digest apart.
`machine.canonical_state()` is the bytes it hashes, and `Machine.digest_bytes(data)` the hash,
jennings' `FlatMemory.digest` (`jennings_core::flat::Digest`) over `data` as one span.
`crates/moses-core/src/digest.rs` builds them natively, `vagrant_moses.digest` from the Python
machine; `tests/test_digest.py` and `tools/diff_machines.py` check that the two agree.

Neither changes the machine: the VIC-II and both CIAs are brought to the CPU's cycle, as a
CPU access would bring them, on copies (the native core's scheduler, chips and lines; a clone
on the Python machine). The SIDs' chips are clocked to it as a read would.

The absolute cycle is left out: no later behaviour depends on it. Every time in the state is
kept relative to it: scheduled events and inputs, the beam's clock, the CIA timers' pauses and
ICR access windows, the SID bus's time to live. Machines a whole number of frames apart in the
same state digest equal and run alike; a cycle apart, their beams differ and so do the digests.
Left out as well: the ROMs and the SID devices' objects (machines compared share them), the
event log, the write logs (the tape's too), hooks, watches, watchpoints, the recorder and profiler, and the driver's parked
flag (`Program` state, not the machine's).

The layout, version 1, all little-endian (`bool` one byte):

| Part | Bytes |
| --- | --- |
| header | version `u8` (1), NTSC `bool` |
| CPU | `a x y sp p` `u8`, `pc` `u16`; the cycle sequencer: layout `u16` (the opcode, 256 for the interrupt sequence, which `BRK` shares), `idx base exec_at` `i32`, `rmw taken cross` `bool`, `op_pc dummy vec_addr target` `u16`, `d1x1 jammed` `bool` |
| bus | `port_dir port_data last_read` `u8`, open-bus seed `u32`, DMA pending `bool`, pending I/O writes: count `u16`, then `addr u16, value u8` each |
| lines | `ic i32`, `pin nmi iflag rdy bool`, `cc i32`, `asserted` 4 `bool`, `irq_cause u8`, `irq_count i32`, `nmi_cia restore bool` (`Lines::save`) |
| VIC-II | `Vic::canon`: NTSC, the 64 registers, sprite DMA (`exp_flop dma u8`, `mc_base mc` 8 `u8`), `irq_flags irq_mask yscroll u8`, `raster_y u16`, `line_cycle u8`, `bad_lines_enabled bad_line raster_cond vblanking bool`, BA `bool`, `raster_clk` minus the CPU's cycle `i64`, then its 3 events |
| CIA 1, CIA 2 | `Cia::canon` with the ports: `PRA PRB DDRA DDRB SDR CRA CRB`; per timer `counter latch u16, state u32, last_control u8, pb_toggle bool, pause i64` (relative when positive); `new bool, icr idr idr_temp u8, scheduled asserted bool`, the cycles since the last ICR read and write `i64` (capped at 2); its 9 events. Then the 16 registers as written, the 8 key-matrix rows and the 2 joystick bytes |
| scheduler | count `u8`, then each pending event in firing order: id `u8`, trigger minus now `i64` (half-cycles) |
| inputs | count `u32`, then each scheduled input in order: cycle minus the CPU's cycle `i64` (0 when due), kind `u8` (key 0, joy 1, restore 2, freeze 3, tape button 4, tape seek 5), its arguments as 3 `u8` (zero-padded). Tape buttons use stop 0, play 1, record 2, rewind 3, forward 4. Seek appends the pulse as `u64` after three zero bytes |
| REU | present `bool`; then `size_kb u32`, `status command u8`, `c64 c64_shadow base base_shadow u16`, `bank bank_shadow u8`, `length length_shadow u16`, `int_mask control latch u8`, `armed busy line bool`, `kind u8`, `left u32`, `host u16`, `raddr u32`, `hstep u16`, `rstep u32`, `phase after_write bool`, `delay u8`, `last over tail bool`, `phantom mask value rv u8` |
| SIDs | count `u8`, then by base: base `u32`, logged `bool`; a `NativeSid` (or any device with `state_bytes`) adds its canonical state's length `u32` and bytes ([devices.md](devices.md)) at the CPU's PHI1 cycle; a Python device adds nothing |
| padding | zeros to a multiple of 16 bytes |
| memories | the REU's RAM (if any), the colour RAM (1 KiB), the RAM (64 KiB) |
| serial bus | only with a drive attached, below; zero-padded to a multiple of 16 bytes |
| cartridge | only with a cartridge attached: `CART`, `hw_type u16`, the ROM's hash `u128`, `bank u16`, `reg ctrl u8`, `exrom game ram enabled freezing bool` (lines asserted), RAM length `u32` and bytes, NMI held `bool`; zero-padded to a multiple of 16 bytes |
| tape | only with a tape inserted: `TAPE`, the pulses' hash `u128` (`digest_bytes` of them as `u32` each), their count and the position `u64`, the cycles of motion to the next edge `i64` (0 past the last), `motor write bool`, the key `u8` (stop 0, play 1, record 2); zero-padded to a multiple of 16 bytes |

The optional blocks after the memories come in this order, each only when present: the
serial bus, the cartridge (tagged `CART`), the tape (tagged `TAPE`).

A chip's events are listed as `(index, trigger - now)` in firing order, padded with `(0xFF, 0)`
to one slot each (`sched::put_relative`). Event ids: VIC-II 0, badline 1, raster edge 2, IRQ
clear 3; CIA `n` from `4 + 9n`: timer A, A's skip, timer B, B's skip, interrupt, IDR update,
IRQ set, IRQ clear, Timer B's cascade tick.

With drives attached the serial bus follows the memories (`Bus::canon`), its times absolute:
the C64's clock, the quantum and the rise time's bits `u64`, the lines the C64 holds `u32`;
SRQ as the C64 would next find it, its falls up to the wires' horizon
(`Wires::horizon`: the C64's next instruction less the history kept, rise times and jitter)
taken in (its level, whether it fell, whether the C64 has looked and whether its last look
is after the horizon, `bool` each; that look's cycle `u64`, else 0); the wires' canonical
state (`Wires::save_canonical` at the C64's next instruction: every clock's segments,
source's drives and gate's armings cut at the horizon, so it does not depend on how much
history runs split differently kept), length-prefixed `u64`; then the drive count `u32` and each
drive's `Drive::canon`, length-prefixed `u64`: its `save` (CPU, lines, RAM, chips,
mechanism) with its tracks (the GCR tracks given or written and the WD1772's) replaced by
their hash `u128`, its faults, its ROM's hash and its mirrors. A drive keeps its tracks' hash
until the mechanism or the WD1772 changes the tracks (a write, a track set, an insert, a
load), so a digest hashes them once per change. Machines in the same state at different
cycles digest apart once a drive is attached, as the bus's times are absolute.

The native digest hashes the memories where they lie, so its cost is about that of jennings'
`mem.digest` of the 64 KiB RAM, plus the REU's RAM when there is one;
`tests/test_digest.py::test_digest_timing_is_reported` prints it (`pytest -rP`). The Python
machine's takes milliseconds and, as it works on a clone, is refused while the machine runs;
the native machine's may also be taken from a hook, but for one with a drive attached.

## Driver programs

`vagrant_moses.program.Program(budget, marker=None, max_ops=1 << 24)` is a program for a
register machine that drives the keyboard and runs the machine to program counters
(`crates/moses-core/src/prog.rs`; `program.py` is the Python reference). `machine.run_program(p)`
runs it on either backend and returns `Outcome(status, code, cycle, frames, outputs)`; the
native machine runs it inside `Core::run` with the GIL released and no Python call per op.
The builder methods append one op each and return the program; `label(name)` names the next
op as a branch target; `code` is the validated `(name, *operands)` tuple with labels resolved,
`native()` the native machine's compiled form (cached, reusable on any machine).

There are sixteen `u32` registers `R[0]`-`R[15]`, all 0 at the start. A source operand `s` is a
register or a `u32` immediate. `budget` caps the cycles from the program's start: every run op
runs to at most `start + budget`. `marker` is a pc whose arrivals every run op counts (a
once-per-frame pc makes `FRAMES` a frame counter). `max_ops` caps the ops executed.

| Op (builder) | Effect |
|---|---|
| `KEYS rows` (`keys`), `KEYS_CLEAR` (`clear`) | CIA 1's matrix = the 8 row bytes (as `keymatrix`); all released |
| `KEY row col down` (`key`) | hold or release the key at PA line `row`, PB line `col` |
| `KEYR r down` (`keyr`) | the same for key `r & 63` = `row * 8 + col` |
| `RUN_TO pcs [leave] [limit]` (`run_to`) | run until the CPU is about to execute a pc in `pcs`; nothing when parked at one already, unless `leave`. With `limit` (an immediate or a register), the program ends with status `limit` after `limit` cycles without one |
| `COUNT_TO pc n` (`count_to`) | run until the CPU has been about to execute `pc` `n` more times (`n` = 0: nothing) |
| `STEP n` (`step`) | run `n` decodes on: `n` instructions (an interrupt entry is not one; its handler's first instruction is) |
| `LD r addr [idx]` (`ld`) | `r` = the byte at `addr + idx` (16-bit wrap) as the CPU sees it under the live banking, with no side effect; the I/O page as `LDIO` |
| `LDR r addr [idx]` (`ldr`) | `r` = the RAM byte, whatever the banking |
| `LDIO r addr [idx]` (`ldio`) | `r` = the I/O register as a CPU read now would return it, whatever the banking, read on copies of the chip, scheduler and interrupt lines so nothing changes: VIC-II `$D000-$D3FF`, colour RAM `$D800-$DBFF`, CIAs `$DC00-$DDFF`, the I/O1/I/O2 bytes a cartridge drives |
| `MOV`/`LDI` `ADD SUB AND OR XOR SHL SHR` `d s` | `d = s`, `d op s` mod 2^32 (shifts by `s & 31`) |
| `ADD8 SUB8 d s` | `(d ± s) & 0xFF` |
| `CYC lo [hi]` (`cyc`) | `hi` = the cycle's high 32 bits, then `lo` = its low 32 bits |
| `FRAMES r` (`frames`) | `r` = marker arrivals counted so far |
| `BEQ BNE BLT BGE a s label` | branch on `a == s`, `!=`, `<`, `>=` (unsigned) |
| `BMI8 BPL8 r label` | branch when bit 7 of `r` is set / clear (after `SUB8 d, cur`: the sign of `target - cur` on a wrapping 8-bit compass) |
| `JMP label`, `DJNZ r label` | jump; `r -= 1` and jump unless it is now 0 |
| `OUT r`, `OUTMEM addr len` | append `r`; append `len` bytes as `LD` reads them |
| `HALT s` | end with status `halt`, code `s`; running off the end is `HALT 0` |

A run op is a stop through the trap machinery: the op's pcs (and the marker) are the watch set,
the program's own native trap counts each decode at one of them, and the decode that completes
the op sets `stop`, so the run returns after that cycle with the instruction at `cpu.pc` decoded
and not executed (VICE checkpoint semantics). The machine is then parked at that pc; any later
run that advances the clock unparks it. A host that sets `mpu.pc` while the CPU stands at a
decode moves it: `machine.moved()` is then true, and the next run (or run op) decodes again at
the new pc before it executes anything, calling the decode hook and the trap and feeding the
recorder as an arrival there would; a run op does not count the old pc as parked. Both
backends do this. `n` of `COUNT_TO` and `STEP` may be a register.

`status` is `halt` (`code` the `HALT` code), `budget` (a run op reached `start + budget`;
`code` its op index), `limit` (a `RUN_TO` ran its `limit` cycles, ending no later than the
budget; `code` its op index), `jam` (the CPU jammed; `code` the run op's index), `ops`
(`max_ops` executed; `code` the next op's index) or `fault` (an `LD`, `LDIO` or `OUTMEM` met
an address with no side-effect-free view, the SID and expansion pages under I/O; `code` the
address). `outcome.reached` is `status == "halt"`: every run op reached its target.
A `budget` or `limit` stop leaves the machine at that cycle, mid-instruction if need be, and
not parked: a later program (or `run`) continues exactly as if the run had not stopped, so
`run_to(pcs, limit=n)` repeated until it is not `limit` ends where `run_to(pcs)` does, with
no clone kept to back out of (`tests/test_program.py`). The cycles a program took are
`outcome.cycle` minus the machine's cycle before it.
`cycle` is the machine's cycle at the end, `frames` the marker count, `outputs` the values
appended, also those before a fault. The trap, decode and port hooks, `arm_at` and the
[watchpoints](#watchpoints) are set aside while the program runs and restored after; `on_event` and `on_io` keep being called.
A SID callback's exception ends the program and is raised. `run_program` is refused while the
machine runs or the SMC recorder is armed.
Inputs scheduled with `schedule_inputs` ([c64.md](c64.md#joysticks-restore-and-the-input-schedule))
apply at their cycles during the program's runs, beside its own `KEY` ops.

### Calling a routine

`vagrant_moses.program.call(machine, pc, a=0, x=0, y=0, *, limit, stop=None, sp=None, p=0x04)`
calls the routine at `pc` on either backend with these registers and returns the cycles it
took, to the end of its `RTS`, or with `stop` until the CPU is about to execute that address.
It pushes a return address on the machine's stack (from `sp` if given): the stack byte that
holds its high half, `$0100 + sp`. Reaching it with the stack pointer back at `sp` is the
return. The machine is left there with the results in `machine.mpu` and memory. `p` masks IRQs
unless given; an NMI is still taken. `RuntimeError` names where the CPU was when `limit`
cycles passed first or it jammed.

## Batched forks

`vagrant_moses.run_forks(base, programs, threads=None, keep=False)` (`base.run_forks(...)`)
runs each program on its own fork of the idle `base` and returns the outcomes in program
order; with `keep`, `(outcomes, forks)`, each fork a machine as `clone()` makes it, left where
its program ended. The native machine claims `base`, releases the GIL for the whole batch and
runs the forks on `threads` scoped threads (default: one per core), each taking the next program
from a shared counter, forking `base` itself (forks only read it) and dropping the fork after
its program unless `keep`. Each fork's result depends only on `base` and its program, so the
outcomes do not depend on the thread count or the scheduling. The SIDs must be `NativeSid`s
(a shared Python device would see the forks' writes interleaved): their `on_read` is called
with the GIL re-acquired and is shared by the forks, so it must not depend on its call order.
The Python machine runs the forks in turn on clones, the reference the native batch equals.
A [segment profiler](#segment-profile) armed on `base` takes in the batch's segments.
`tools/bench_forks.py` reports forks/s and emulated frames/s by thread count.

## Segment profile

`machine.profile_segments(boundaries=None, max_insns=256, calls=False)` arms a profiler on the
native machine (`crates/moses-core/src/seg.rs`; the Python machine raises `NotImplementedError`)
that cuts the CPU's work in every later `run`, `run_program` and `run_forks` into *segments*
and counts each segment's key. It measures how much work a value-guarded replay cache could
skip; nothing is replayed. Re-arming starts afresh, `enabled=False` disarms, and
`segment_profile(top=10)` returns the summary (`None` when not armed).

### Segments

A segment opens at a decode (the CPU about to execute the instruction at `pc`) and closes at
a later decode; its cycles run from one decode's cycle to the other's. It ends when:

| end | at |
|---|---|
| `cap` | `max_insns` instructions (1 to 2^20) |
| `pc` | a decode at a pc in `boundaries`, or with `calls` the decode after a `JSR`, `RTS` or `RTI` |
| `host` | a decode where a hook that may change the machine runs: the decode hook, or a trap whose watch holds the pc (a driver program's trap only counts and stops, and is none) |
| `run` | the end of the run: the segment closes at the last decode before it |
| `io` | an instruction that reads or writes `$D000-$DFFF` with I/O mapped, or `$00/$01`, or writes `$FF00` with an REU attached |
| `event` | an instruction in which the CPU stalled (BA low or an REU DMA at a read cycle) or a scheduler event changed the IRQ pin, NMI or the interrupt clock `ic` |
| `irq` | an interrupt sequence starting after the instruction, or a BRK |

`io`, `event` and `irq` (the *early* ends, `early_cycles`) and `run` close the segment at the
previous decode: the instruction they happened in belongs to no segment, nor do interrupt
sequences and the instruction a run resumes mid-way (a run op stops with an instruction
decoded and not executed). Segment ends need no lookahead: the profiler notes the cut while
the instruction runs and falls back to the state it kept at the previous decode.

Why a replay would be exact. The run loop (`Core::cycles`) consults three things outside the
CPU: `ln.rdy` and `s.dma` at a read cycle (a stall; else the cycle proceeds regardless of
either), the interrupt lines at `fetch` and `decode` (`ic`, the pin, NMI, the I flag), and
the scheduler, which only changes the CPU's world through those lines, BA and the chip
registers. Inside a segment no read cycle stalled and no event changed the lines, so the
cycle sequence is that of a machine with RDY high and the lines fixed at their entry state;
the chips are reached only through I/O, which a segment holds none of, so they never see the
CPU. Every byte the CPU consumes goes through the bus read (`Sys::read`: opcode and operand
fetches, data, pointers, stack pulls, vectors, dummy reads), so given the entry state the
reads determine the instructions, their cycles (page crosses, branches), the writes and the
exit state; the beam position does not enter. The bank bits cannot change inside a segment
(`$00/$01` are cut), so a write lands in the same place. `on_event` and `on_io` are taken
to observe only: a sink that changes the machine mid-segment is outside the argument.

### Key and effect

The key is `(entry pc, A, X, Y, SP, P, bank bits, lines, read hash, read count)`: the lines are
the IRQ pin, NMI, the I flag and a pending interrupt (`ic` set) at entry; the read hash runs
over every `(address, value)` the segment read, fetches included, so self-modified code is a
different key. The effect is `(write hash, exit registers, cycles)`, the write hash over every
CPU write and push in order. Both hashes step `h = (h ^ (addr << 8 | value)) * K`, a bijection
of the state per input, so streams differing in one element never collide. A key seen again
with a different effect counts a `conflict`, which an exact definition keeps at 0.

### Forks and scopes

A fork (`clone`, each `run_forks` fork) is armed afresh with the same boundaries and records
into its own table: `run_forks` folds each fork's table into its worker thread's, joins the
workers' and takes the batch into the base's profile, all commutative sums and minima, so the
summary does not depend on the thread count. Fork `i` of the `b`-th batch is source `(b, i)`;
the profiled machine's own runs are `(0, 0)`. A kept fork is armed afresh.

| field | value |
|---|---|
| `cycles` | cycles run while armed (forks included) |
| `segments`, `segment_cycles`, `instructions` | segments recorded and their cycles and instructions |
| `early_cycles` | cycles of segments with an early end |
| `ends` | `{end: (segments, cycles)}` |
| `lengths` | `(lo, hi, segments, cycles)` per power-of-two instruction count |
| `distinct` | keys seen |
| `saved` | `{"machine", "batch", "global"}`: cycles of the occurrences after a key's first in its source, in its batch (the machine's own runs are a batch), and anywhere: what a cache of that scope would skip |
| `recurrent_cycles` | cycles of every occurrence of a key seen more than once |
| `top` | the entry pcs by `saved["global"]`: `pc`, `keys`, `occurrences`, `cycles`, `saved`, `first` source |
| `conflicts`, `batches`, `forks` | as above |

### Overhead

The profiler's feeds compile into a second instance of the run loop: `Core::run` dispatches to
it through `seg::Profiled`, a host with `Host::SEG` set, only while a profiler is armed, so an
unarmed machine pays one branch per `run`. Armed, a read or write costs a multiply, a decode a
few stores, a segment a probe of a 256-slot direct-mapped write-back cache in front of its
table. `tools/segment_profile.py` reports the overhead and the summary of `bench_forks`'
`play` workload (`--workload keys`: the main loop reads the keyboard into the copy pointer, so
forks diverge by key column), with `--max-insns`, `--calls` and `--boundaries`.

### A replay cache on the same keys

The key is the cache's guard and the effect its payload. Indexed by the entry state, a cached
segment keeps its reads as `(address, value)` up to the first write of each address (later
reads of it are the segment's own); a hit needs every such byte to hold that value under the
entry bank bits, the next chip event that can reach the CPU (BA low at a read cycle, a line
change) to lie after the segment's cycles, and no host hook due inside it. It then applies
the writes (address to final value), the exit registers (with jennings' cycle and step
counters advanced), runs the chips to the exit cycle and resumes at the exit decode. The
profile's `saved` cycles are the hits such a cache would have had with every guard checked
for free.

## Hooks

- `set_trap(callback, watch)`: before decoding, while `pc` is in `watch` (a set of
  addresses or `machine.WATCH_ALL`), call `callback(machine)`; a true return means the
  callback ran a call and moved `pc`, and the fetch is checked again. The callback may
  read and write RAM, registers (`machine.mpu`), `machine[...]` and `machine.watch`.
- `arm_at(idle_pc)`: nothing is watched until the CPU first decodes at `idle_pc`, then
  `WATCH_ALL`.
- `on_port_write(callback)`: once armed, called with the machine after an instruction
  that wrote `$00`/`$01` (a host `machine[0 or 1] = v` calls it at once). It is called
  once per instruction, not once per write.
- `set_decode_hook(callback | None)`: called before every decode, before the trap.
- Any hook may set `machine.stop = True`; `run` returns after the cycle that decoded (the
  Python machine's `run` honours `stop` too).
  An exception from a hook, device or sink ends the run and is raised from `run`.

## CPU access capture

```python
from vagrant_moses.machine import ACCESS_CHIPS

m.access_arm(limit=65536)
m.run(m.cycle + 20000, boundary=True)
rows, dropped = m.access_array()
m.access_disarm()
for row in rows[~rows["dummy"]]:
    print(row["cycle"], hex(row["pc"]), hex(row["addr"]), ACCESS_CHIPS[row["chip"]])
```

The native machine records the same CPU data transfers as [watchpoints](#watchpoints)
without stopping. The ring retains the latest `limit` accesses (default 4096).
`access_array()` drains it and returns the array and number of lost accesses since
the previous drain. Losses include evictions and transfers with no timing slot
if a host edits the opcode after decode. `take=False` leaves both intact. Re-arming starts afresh.
If armed partway through an instruction, capture starts at the next fetch.
`access_armed` reports whether capture is on and `access_limit` the ring's size, 0 when
it is off. A clone starts disarmed.

`machine.ACCESS_DTYPE` gives the packed fields. `cycle` is the absolute transfer
cycle. `start` is the instruction fetch cycle, matching `history_array()["cycle"]`.
`pc` and `op` identify the instruction. Hardware interrupt entry has `op=256`,
the interrupted PC and its own start cycle. `addr` is the original bus address,
`mapping` the CPU port and cartridge bits at the access in the history format,
and `chip` indexes `ACCESS_CHIPS`. `value` is the transferred byte, `write` indicates
a store, and `dummy` marks indexed dummy reads and I/O read-modify-write
dummy writes. Fetches, DMA and host edits are excluded.

Drain at instruction boundaries to keep each instruction's accesses together.
The core can issue pointer reads and RAM transfers together and assign their
individual bus cycles using jennings' instruction timing. With mid-instruction
drains the timestamps in different batches can therefore overlap.
Use [scanout](raster.md) register writes at cycles strictly before the access
to recover its active VIC layout.

## Monitor edits

The native machine reads and edits its state as a monitor does, at any stop:

- `monitor_read(space, start, count, bank, effects)` returns `count` bytes from `start`,
  ending at `$FFFF` at the latest. `space` 0 is the C64 and `space` 1.. the drive on unit
  `space + 7`. On the C64 `bank` 0 is the CPU's mapping, 1 RAM, 2 RAM with the BASIC,
  character and KERNAL ROMs in place, and 3 bank 2 with I/O at `$D000-$DFFF`; a drive
  ignores `bank`. With `effects` a register read is the CPU's own; without, it is the value
  such a read would give and the machine's state is kept.
- `monitor_write(start, bank, data)` writes `data` into the C64's memory from `start`,
  wrapping at `$FFFF`. Bank 0 writes as the CPU does under its mapping, and an I/O address
  of bank 0 or 3 writes the register. Any other address writes RAM in bank 1, and in banks
  2 and 3 only where no ROM is. A write to `$00`/`$01` calls the port hook. A drive's
  memory is written with `drive_write(unit, addr, data)`.
- `monitor_set_regs(unit, (pc, a, x, y, sp, p))` sets a CPU's registers: `unit` 0 the
  C64's (`m.mpu`), 8.. the drive's on that unit (`drive_cpu(unit)`).

A `monitor_write` or a C64 `monitor_set_regs` at a decode makes the next run decode the
instruction there again, from the edited `pc`, opcode and operands. A C64
`monitor_set_regs` also clears the [copy provenance](#copy-provenance) origins of A, X
and Y.

## Watchpoints

Data watchpoints stop the native machine's run at the CPU's own data accesses, and pc
breakpoints at the decode of an address (no pure-Python equivalent: the Python `Machine`
raises `NotImplementedError` from `watchpoint` and `breakpoint`).

```python
w = m.watchpoint(0xD020, 0xD021, "w")              # writes of $D020-$D021 inclusive
m.watchpoint(0x00A2, 0x00A2, "w", changed=True)     # writes that change the byte
m.watchpoint(0xC000, 0xC0FF, "r", value=0x80, mask=0x80)  # reads of a byte with bit 7 set
m.watchpoint(0xC000, 0xC1FF, dummy=False)           # no dummy accesses
b = m.breakpoint(0xFF48)                            # before the instruction at $FF48 runs
m.run(limit)
m.last_stop     # Stop(reason, pc, addr, value, old, target, cycle, dummy, targets, write,
                #      chip, unit) or None
m.pending_hits()  # hits waiting for a decode to stop at
m.pending_break() # id of the breakpoint owed at this decode, or None
m.drop_hits()
m.watchpoints() # [Watchpoint(id, lo, hi, kind, value, mask, changed, dummy), ...]
m.breakpoints() # [Breakpoint(id, addr), ...]
m.clear_watchpoint(w)
m.clear_breakpoint(b)
```

- `watchpoint(lo, hi, kind="rw", value=None, mask=0xFF, changed=False, dummy=True)` watches
  `lo..hi` **inclusive** (as `smc.Recorder.watch`), `kind` `"r"`, `"w"` or `"rw"`, and
  returns the id (ids count up from 0 per machine). With `value`, only a byte `b` with
  `(b & mask) == (value & mask)` meets it; `changed` passes only writes that change the byte
  (reads are not affected). `dummy` defaults to `True`, so dummy accesses hit; `dummy=False` passes none of them (below). `clear_watchpoint(id)`
  clears one (`ValueError` for an id not set) and takes it out of the hits not yet stopped at,
  dropping those that met no other. `watchpoints()` lists those set, oldest first, as
  `vagrant_moses.machine.Watchpoint`.
- The accesses watched are the CPU's data accesses: loads, stores and read-modify-writes,
  the `(zp),Y` and `(zp,X)` pointer bytes, the `JMP (ind)` pointer bytes, stack pushes and
  pulls (`PHA`/`PHP`/`PLA`/`PLP`, `JSR`, `RTS`, `RTI`), and an interrupt's or `BRK`'s three
  pushes and two vector reads. Opcode and operand fetches never hit, nor do the throw-away
  reads of the instruction stream (an implied instruction's read of the byte after its opcode,
  a branch's reads, `RTS`'s read of the byte it returns past, an interrupt's first cycle), REU
  DMA, or the host (`machine[...]`, `ram`, hooks).
- Dummy accesses count with `dummy=True`: an indexed mode's read at the uncarried address
  (`abs,X`, `abs,Y` and `(zp),Y` loads across a page, every such store or read-modify-write).
  The zero-page indexed modes' reads of the unindexed address are not modelled and never hit. A read-modify-write of an I/O register gives two write hits, the dummy write
  of the old byte (`dummy=True`) and the real write; one of RAM gives one, the real write:
  the RAM dummy write is not modelled.
- A hit is a `vagrant_moses.machine.Stop`: `reason` `"watch"`, `pc` the accessing
  instruction's (for an interrupt sequence's pushes and vector reads, the pc it pushes),
  `addr`, `value` the byte read or written, `old` the byte a write replaces (`None` for a read;
  an I/O register's as a read just before would return it, the RAM byte under SID and the
  expansion areas), `targets` the ids of every watchpoint the access meets, in the order
  set, `target` the first of them, `cycle` the cycle of the access's own bus cycle, `dummy`
  as above, `write` whether the access was a write, and `chip` what it reached as the banking
  resolved it then: a name of `smc.TARGETS` (`"ram"`, `"vic"`, `"sid"`, `"colour"`, `"cia1"`,
  `"cia2"`, `"io1"`, `"io2"`), `"basic"`, `"chargen"` or `"kernal"` for a read of a ROM,
  `"port"` for `$00`/`$01`, or a cartridge's `"roml"`, `"romh"` or `"open"`
  ([devices.md](devices.md#cartridges)), with its `bank`. A write under a ROM reaches `"ram"`
  (but in Ultimax). An access meeting several
  watchpoints hits once, for all of them.
- The run stops at the **next decode after the access**, the instruction boundary every hook
  stop uses: the accessing instruction completes (all its writes included) and the next is
  decoded but not run, `m.mpu.pc` its pc and `m.cycle` one past its opcode fetch. When an
  interrupt is taken before that decode, the stop is at its handler's first decode, after
  the entry's pushes. `stop` is set and `last_stop` holds the hit; a run that ends any other
  way (limit, trap or hook stop) leaves `last_stop` `None`. The decode hook and trap still
  run at that decode, once. Every hit is a stop of its own: an instruction that makes several
  (`INC` of a watched byte with `"rw"`, a `JSR` pushing two watched bytes) stops at that one
  decode once per hit, each later `run` returning at once with the next, oldest first.
- `pending_hits()` counts the hits waiting: queued by the instruction in progress or already
  run, not yet stopped at. A `run` to a `limit` at or before `cycle` runs nothing and delivers
  none; a run with time to go from a decode delivers the oldest at once, `cycle` unchanged.
  `drop_hits()` discards them all, and a breakpoint owed behind them (below).
- `breakpoint(addr)` returns the id of a pc breakpoint (ids count up from 0 per machine, apart
  from the watchpoints'); `clear_breakpoint(id)` clears one (`ValueError` for an id not set),
  `breakpoints()` lists those set, oldest first, as `vagrant_moses.machine.Breakpoint`. Several
  at one address stop as one. Breakpoints do not use the `set_trap` slot.
- A breakpoint stops the run at a decode of its address, before the instruction there runs:
  `last_stop` is `Stop("break", pc, None, None, None, None, cycle, False, (), False, None)`
  (`unit` `None`),
  `cycle` the opcode fetch's (`m.cycle - 1`), `m.mpu.pc` the address. An interrupt taken
  instead of the decode defers it to the decode after the handler returns. A run never stops
  at a breakpoint on the decode it starts at, including the re-decode of a pc the host moved
  (`m.mpu.pc = addr` at a stop): resuming runs that instruction. The one exception is a
  breakpoint owed there (below).
- At a decode, in order: the oldest hit waiting is popped (as above), the decode hook and the
  trap run (once), then, at the pc they leave, a breakpoint is checked. A trap that moves pc
  off a breakpoint's address skips it; one that moves pc onto one stops there. A hook stop at
  that decode reports the breakpoint in `last_stop`.
- Stops come in time order. The hits waiting at a breakpoint's decode were made by the
  instructions already run, so they come first and the breakpoint is owed: the run stops
  with the oldest hit, each later `run` returns at once with the next, then the `run` after
  the last hit returns at once with the breakpoint, `cycle` unchanged. The `run` after that
  moves on. The decode hook and trap do not run again for these stops. `pending_hits()`
  counts only the hits, never the owed breakpoint; `pending_break()` gives the owed
  breakpoint's id (the oldest set at its address), `None` when none is owed at this decode
  (the Python `Machine` always returns `None`). A `run` to a `limit` at or before `cycle`
  keeps the breakpoint owed.
- A `run` delivers an owed breakpoint only if it starts at that same decode: the same
  `cycle`, `m.mpu.pc` at the breakpoint's address, and a breakpoint still set there.
  Otherwise the owed breakpoint is dropped, and the rule that a run never stops at the decode
  it starts at applies:
  - the host moves pc (`m.mpu.pc = addr`, `addr` another address): the run re-decodes there
    and drops it. Setting pc back to the breakpoint's address before the run leaves the
    decode as it was, so the breakpoint is still delivered;
  - `clear_breakpoint` drops it once no breakpoint is left at its address. Clearing one of
    several there keeps it; setting a new one there after the last was cleared does not bring
    it back;
  - `drop_hits()` drops it with the hits. Use `drop_hits(brk=False)` to keep
    the breakpoint, or `drop_hits(hits=False)` to keep the hits in order.
    Both flags default to true. With both false the queue is unchanged.
  - a clone carries no watchpoints or breakpoints, so it owes none.
- `cycle` is computed for accesses inside the instruction's execution: the core runs an
  instruction's RAM accesses together on one of its cycles, not each on its own. Each is
  placed on its bus cycle by jennings' `access_offset` (the 6510's documented cycle order):
  cycles already run as they ran, RDY stalls included, later ones counted on (writes do not
  stall). I/O writes, dummy reads, interrupt pushes and vector reads are checked on the cycle
  they are made.
- Watchpoints and breakpoints are checked by a second instance of the run loop, which
  `Core::run` dispatches to only while one is set (`wp::Watched`, a host with `Host::WATCH`,
  as the segment profiler's `seg::Profiled`): with none set, a run pays one branch. The first
  set from a hook, while none was, takes effect from the next `run` at the latest. Drive runs
  (`Bus::run`) stop at a hit or breakpoint as for any hook stop ([drives.md](drives.md)). A
  clone carries no watchpoints or breakpoints, and driver programs set them aside.
- Drives attached to the machine take breakpoints and watchpoints of their own
  (`drive_breakpoint(unit, addr)`, `drive_watchpoint(unit, lo, hi, ...)`,
  [drives.md](drives.md#drive-stops)): their stops have `Stop.unit` the drive's unit, and
  `pending_hits(unit)`, `pending_break(unit)` and `drop_hits(unit)` give and drop that
  drive's (`unit=None`, the default, the C64's). C64 and drive stops come in time order.
  `last_stop` is the C64's stop, else the stop of the drive that ended the run.
  `drive_step(unit)` and `run_until_drive(unit, cycle)` stop a run at that drive's next
  instruction start, or its first at or after its cycle `cycle`
  ([drives.md](drives.md#drive-steps)).

## Cartridge mappings in recorders

Use `vagrant_moses.cartridge.mapping(value)` to decode a mapping integer. It returns
`Mapping(port, bank, exrom, game, ram_on)` for a cartridge and `None` without one.
The low three bits are the effective CPU port bits. Bits 3 and 4 indicate asserted
EXROM and GAME, bit 5 selects cartridge RAM, bit 6 indicates a cartridge is present
and the bank number starts at bit 7. ROML and ROMH share the bank selector.

- `smc.Tracer.facts().banks` lists the mappings observed at each instruction
  start. Without a cartridge these are the port bits alone.
- `Copy.src_mapping` and `Copy.dst_mapping` describe the load and store separately
  (zero without a cartridge). `src_bank` and `dst_bank` give the bank number for a
  ROML or ROMH access and `None` for other chips. A store to RAM under ROM has
  no destination bank.
- The segment profiler includes the mapping in every entry key. Its `top`
  rows separate mappings at the same PC and include `mapping` and `bank` when
  a cartridge was attached.

## Instruction history

On a native machine, `m.history_arm(limit=4096)` starts an empty ring of the
latest `limit` C64 instructions (positive). `m.history()` returns a list of
`vagrant_moses.machine.C64Instruction(cycle, pc, a, x, y, sp, p, bytes, interrupt)`
in execution order. `cycle` is the opcode fetch cycle. The three bytes are the
opcode and the next two bytes under the mapping at decode, including any
bytes beyond the instruction. The first instruction of a handler carries
`"IRQ"`, `"NMI"` or `"BRK"` in `interrupt`, otherwise `None`. An interrupt
sequence has no opcode of its own. A stopped instruction enters the ring
once it runs, so an instruction parked at a breakpoint appears on resume.

`m.history(take=True)` drains the ring. `m.history_armed` reports whether it is
recording and `m.history_limit` the ring's size, 0 when it is not. `m.history_disarm()`
clears it and stops recording. Like drive history, it is excluded from the digest and a
clone starts disarmed.

`m.history_array(take=True)` drains the same ring into a read-only NumPy
array in execution order. Use `take=False` to retain the records. The
array owns a snapshot through its backing bytes and stays valid as the
machine runs. Its packed `vagrant_moses.machine.HISTORY_DTYPE` fields are
`cycle` (uint64), `pc` (uint16), `mapping` (uint16) and `bytes` (three
uint8s per row). Bits 0–2 of `mapping` give the processor port mapping
at opcode fetch, even without a cartridge. Bits 3–6 hold asserted EXROM, asserted GAME,
cartridge RAM enable and cartridge presence. The selected bank starts
at bit 7. Use `rows["mapping"] >> 7` for the bank per fetch and
`cartridge.mapping(int(row["mapping"]))` for the full cartridge selection.

## Opcode coverage

The opcode coverage recorder keeps the first fetch of each opcode the C64 CPU runs at each
PC, for a caller that needs the code a run reached and not its order (no pure-Python
equivalent: the Python `Machine` raises `NotImplementedError` from `coverage_arm`).

```python
m.coverage_arm()              # record from now; re-arm: afresh
m.run(limit)
rows = m.coverage_array(take=False)   # read-only, COVERAGE_DTYPE: cycle, pc, opcode
rows[rows["cycle"] < end]     # the pairs instructions fetched before `end` ran
m.coverage_array()            # the same, the recorder emptied
m.coverage_armed              # True
m.coverage_disarm()           # stop, dropping the rows
```

- The rows are one per pair of `pc` (uint16) and `opcode` (uint8), in execution order, with
  the `cycle` (uint64) of its first opcode fetch: what an [instruction
  history](#instruction-history) long enough to hold the run lists for the first of each
  pair. A pair is among the instructions fetched before a cycle exactly when its row is, so a
  run may go past an end that is known only afterwards.
- The instructions are the history's: one parked at the end of a run, or at a breakpoint,
  enters once it runs, a `JAM` enters, an interrupt sequence has no row of its own, and a
  byte rewritten to another opcode is another pair.
- `take=True`, the default, empties the recorder and leaves it armed: each pair is recorded
  again at its next fetch. An array owns its rows and stays valid as the machine runs.
- The recorder is excluded from the digest and changes no run; `reset` keeps it, a clone
  or a restored checkpoint starts disarmed. Armed alone it runs an instance of the run loop
  of its own, without the watchpoints' checks. Armed from a hook, it records from the next
  `run` at the latest.

## Copy provenance

The copy provenance recorder logs the C64 CPU's stores of a byte it loaded from memory
unchanged, with the address it was loaded from (no pure-Python equivalent: the Python
`Machine` raises `NotImplementedError` from `copies_arm`).

```python
m.copies_arm(limit=65536)   # track from now, the latest `limit` copies kept; re-arm: afresh
m.run(limit)
m.copies()            # [Copy(cycle, pc, dst, src, chip, src_chip, under_io, src_mapping, dst_mapping), ...]
m.copies(take=True)   # the same, the log emptied
m.copies_dropped()    # copies the log dropped, oldest first, since it was armed
m.copies_armed        # True
m.copies_disarm()     # stop, dropping the log
```

- Each of A, X, Y and each stack byte (`$0100-$01FF`) has an origin: the address the byte
  was loaded from, or none. A data load (`LDA`, `LDX`, `LDY` and the undocumented `LAX`, in
  every addressing mode but immediate) sets the register's to its effective address. `TAX`,
  `TAY`, `TXA` and `TYA` carry the source's. `PHA`, and any store of a register with an
  origin into page 1, give the stack byte the register's; `PLA` takes the pulled byte's.
  Every other change of a register clears its origin: immediate loads, `ADC`, `SBC`, `AND`,
  `ORA`, `EOR`, the accumulator shifts and rotates, `INX`/`DEX`/`INY`/`DEY`, `TSX`, and the
  undocumented ALU, read-modify-write and `LAS`/`LXA`/`ANE`/`SBX` forms, even where the
  value comes out the same. `TXS` moves SP, not a byte, and keeps every origin. Any other
  CPU write to page 1 (`PHP`, `JSR`, a read-modify-write, `BRK` and interrupt pushes) clears
  the byte's. Arming, `reset`, `resume` and the host setting a register (`m.mpu.a = ...`)
  clear the registers'; the host's own writes to memory and REU DMA leave the stack bytes'.
- A store logs a copy when the byte it writes is a register with an origin: `STA`, `STX`
  and `STY` in every addressing mode, and `SAX` when A and X hold the same byte with the
  same origin. `PHA` carries the origin to the stack without logging; the other undocumented
  stores (`SHA`, `SHX`, `SHY`, `TAS`) write a combination and never log.
- A `vagrant_moses.machine.Copy` has `cycle` the storing instruction's opcode fetch, `pc` its
  address, `dst` the address stored to, `src` the origin, `chip` what the store reached and
  `src_chip` what the load reached, named as a [watchpoint](#watchpoints) hit's `chip` under
  the banking then: `"ram"` for any RAM (a store under a ROM, or to `$D000-$DFFF` with the I/O
  area banked out, reaches RAM), an I/O chip for a store to the I/O area banked in, `"port"`
  for `$00`/`$01`; a load can also reach `"basic"`, `"chargen"` or `"kernal"`. `under_io`
  is true for a store that reached the RAM under the I/O area (`chip` `"ram"`, `dst` in
  `$D000-$DFFF`).
- The log is bounded as an [SMC](#smc-recorder) watch's: the latest `limit` copies are kept,
  an older one dropped for each new one past that and counted by `copies_dropped()`; with
  `limit=0` nothing is kept and every copy counted.
- Only the C64's CPU is tracked; drives on the serial bus run as before, and runs with drives
  attached log as without. `clone()` copies the recorder, origins and log included: the clone
  logs as the original would. While armed, runs take the run loop instance watchpoints use
  (`wp::Watched`); disarmed, a run pays the one branch that picks it. Armed from a hook, the
  recorder tracks from the next `run` at the latest.

## Call-stack profile

The call-stack profiler counts the C64 CPU's cycles per routine, a `JSR` target or an
interrupt handler's entry, over a shadow call stack, and per raster line, with no host call
per instruction (no pure-Python equivalent: the Python `Machine` raises
`NotImplementedError` from `profile_arm`).

```python
m.profile_arm()         # count from the instruction to run next; re-arm: afresh
m.run(limit, boundary=True)
p = m.profile()         # vagrant_moses.profile.Profile, None while disarmed
p.cycles                # cycles counted
p.routines              # [(entry, kind, calls, self_cycles, total_cycles, stall_cycles)]
p.edges                 # [(caller, callee, calls)], rows of p.routines
p.raster                # cycles per raster line
p.routine_raster        # [routine, line]: self cycles
p.stack                 # rows of p.routines on the shadow stack, the root first
p.row(0x1234)           # the routine entered at $1234 by JSR ("irq", "nmi", "brk", "root")
m.profile(take=True)    # the same, then the counts zeroed
m.profile_armed         # True
m.profile_disarm()      # stop, dropping the counts
```

### Attribution

- An instruction's cycles are those from its opcode fetch to the next opcode fetch: its own
  cycles, the stall cycles in them, and an interrupt sequence that follows it. They count to
  the routine on top of the shadow stack when it was decoded. A `JSR`'s cycles and a `BRK`'s
  or interrupt's entry sequence so count to the caller, the return (`RTS`, `RTI`) to the
  callee; after an `RTI` that lets a pending interrupt in, that entry counts to the handler
  returning. This is how a decode hook sees it (`tests/profref.py`, jennings-handler's
  `profile`), and the profile equals the hook's exactly, stalls aside (a hook cannot see
  them).
- The stack is moved at each decode, from the instruction before and the way the CPU got
  there. First every frame whose SP the stack has risen above closes, SP taken before the
  interrupt's pushes when an interrupt sequence led here. Then, if the instruction before was
  a `JSR`, a frame opens for its target (the decoded pc, or the return address the interrupt
  pushed when one was taken straight after the `JSR`) at the SP it left; then, after an
  interrupt sequence, a frame for the handler at the pc decoded, kind `irq`, `nmi` or `brk`
  as the sequence took its vector: a datasette's FLAG or any other CIA or VIC-II source is
  `irq`, a cartridge's freeze `nmi` entered at the vector the cartridge maps in. Opening a frame first closes any at or below its SP.
- So an `RTS` or `RTI` closes the frame it returns from, and so do `PLA`s or a `TXS` that
  raise SP above a frame: a routine that drops its return address and jumps on is the caller
  from there. An `RTS` used as a jump, its target pushed by the routine, leaves SP at the
  frame's and keeps the frame open. A `TXS` that resets the stack closes every frame it
  passes; a stack that wraps through `$00` closes the frames above the new SP. Frames sit at
  strictly falling SPs, so the shadow stack never holds more than 257 (the root included).
- The root routine (`entry` -1, kind `root`) is the code running when armed; it is never
  closed. A pc the host moved (`mpu.pc = ...`, `resume`, `reset`) opens no frame, a `JSR`
  decoded before it included, but closes those SP has risen above.
- `self_cycles` counts the cycles of the routine's own instructions; `total_cycles` the
  cycles while it was on the stack, once however often it is (recursion), the open frames
  up to the last decode; `calls` the frames it opened. Totals are counted when a frame
  closes, so a run's cost per decode is a few additions, and a stack push or pop per call.
- `stall_cycles` is the part of `self_cycles` the CPU spent halted: BA low for a badline's
  or a sprite's DMA, or an REU transfer, counted to the instruction stalled (a stall on an
  opcode fetch belongs to the instruction before it, as its cycles do).
- `raster[line]` and `routine_raster` place each cycle on the raster line the beam is on in
  that cycle (`beam`), so an instruction crossing a line counts to both.
- The counts cover the cycles from arming to the opcode fetch of the last instruction
  decoded: after `run(..., boundary=True)` exactly the cycles run. Armed at an instruction
  boundary, the counts start at its opcode fetch; armed inside an instruction, at the current
  cycle. `take=True` zeroes the counts and the open frames' starts but keeps the routines,
  whose rows stay the same in every later profile, and the stack; successive takes add up to
  the whole.
- Only the C64's CPU is profiled; drives on the serial bus run as before. `clone()` copies
  the profiler. Watchpoints, breakpoints, copy provenance and the segment profiler run beside
  it unchanged. While armed, runs take the run loop instance watchpoints use
  (`wp::Watched`); disarmed, a run pays the one branch that picks it, and each stall cycle
  a counter's increment (`Lines::stalls`, which the profiler reads at each decode).
  Armed from a hook, it follows calls and interrupts from the next `run` at the latest.
- `tools/bench_profile.py` times it against the decode hook on a long run and checks that
  both agree.

## SMC recorder

`vagrant_moses.smc.Recorder(machine, image, banked=True)` arms the native machine (no
pure-Python equivalent: `smc.AVAILABLE`) with a lift-time 64 KiB `image`. It lives in
`crates/moses-core/src/smc.rs`; the machine feeds it at four points and nothing calls Python:

- every CPU bus write, interrupt/BRK push (`Core::push`) and REU DMA write to RAM;
- the entry kind at the interrupt sequence's vector choice (NMI, IRQ of any source, BRK);
- every decode, before the trap and again after a trap that moved `pc`.

At a decode the writes since the previous one are attributed, by address, to the previous
instruction (its opcode, pc, call and context) or to the entry that pushed them, when the
byte changed; a store of the value already held keeps the old writer. A change of the bank bits
makes the previous instruction the port's writer. Interrupt contexts are a stack of
`(context, frame sp)`, popped while `sp` is above the top frame: an IRQ or NMI entry opens its
own context, a BRK inherits. The entry's hardware vector bytes, then the bytes the instruction
fetches or reads as control are checked, read side-effect free under the live map (RAM under
I/O, the port registers at `$00/$01`): opcode, operands, the `JMP (ind)` pointer with its
page wrap, the `(zp),Y` and `(zp,X)` pointers, and the `RTS`/`RTI` return bytes; the bank bits
too once they differ from those at `begin()`. A decode repeating the previous one (same `pc`,
`x`, `sp` and bank bits, no write or entry since) is skipped.

A checked byte becomes an `Event(writer, writer_op, role, timing, mapping, first)`:

| Field | Values |
|---|---|
| `writer` | `cpu` (`writer_op` the storing opcode), `irq_push`, `nmi_push`, `brk_push`, `reu_dma`, `cpu_port` (`writer_op` the port store's opcode, `None` once the host set the port) |
| `role` | `opcode`, `operand`, `ptr_indirect`, `kernal_vector` (a pointer read at `$0314-$0319` by ROM code), `ret_addr`, `hw_vector`, `bank_reg` |
| `timing` | `async` (an interrupt push, or written in an IRQ/NMI context), `pre_lift` (before `begin()`), `earlier_call`, `same_insn` (by this instruction, in the main context), `same_call_earlier` |
| `mapping` | `rom_vs_ram` (read through ROM differing from the image, or through I/O: the port's writer), `ram_under_rom` (written while ROM was mapped there), `ram_under_io` (in `$D000-$DFFF`), `flat` |

A RAM byte read with no writer and differing from the image is counted as `unowned`; pushes
whose entry never reached a decode are `unattributed`. `unclassified()` returns the count and
the first 16. Events are deduplicated by a 19-bit key (writer, opcode, role, timing, mapping)
in a bitset; `first` is the call index (`begin()`, `next_call()`) or, after
`frame_clock(cycles)`, `(cycle - t0) // cycles` with `t0` the next decode's cycle.
`host_write(addr, value)` writes as the host (a call frame's return address, the port), owned
by no instruction. `deadline` stops the run at the first decode after that cycle and sets
`timed_out`; `finish()` attributes the last instruction's writes; re-arming starts afresh.

### Who writes this

The owner table answers for any byte, between runs, after attributing the writes made since
the last decode. `writers(lo, hi)` returns one `smc.WRITER_FIELDS` row per byte of `lo..hi`
(inclusive): `cycle` (`<i8`, the cycle the writing instruction was decoded on; an interrupt's
pushes take the cycle of its handler's first decode, a DMA write its own cycle; -1 for no
writer), `pc` (`<u2`), `op` (`u1`) and `kind` (`u1`, an index of `smc.WRITERS`: `none`,
`cpu`, `irq_push`, `nmi_push`, `brk_push`, `reu_dma`, `cpu_port`, `reset`, `host`).
`writer(addr)` returns `Writer(kind, pc, op, cycle)` or None when nothing but the host wrote
the byte since arming. A byte's writer is the last write that changed it.
For `$D000-$DFFF`, the recorder keeps separate writers for I/O and underlying
RAM. Both queries use the current store mapping. For example, `$01 = $35`
selects I/O and `$01 = $34` selects RAM on a standard C64. Changing the mapping
preserves both writers. The I/O comparison uses the same old byte as the
watch log, even when no watch is armed.

`watch(lo, hi, limit=4096)` logs every CPU store, interrupt or BRK push and DMA write to
`lo..hi` from then on, a store of the value already held included, keeping the latest `limit`
(0: none, only counted); it returns the watch's index. `writes(i)` returns `Writes(log,
dropped)` and empties the log: `log` holds `smc.WRITE_FIELDS` rows (17 bytes: `cycle` `<i8`,
`addr` `<u2`, `pc` `<u2`, `value`, `old`, `op`, `kind`, `target`), oldest first, and `dropped`
counts the writes the watch has dropped since it was set. `target` indexes `smc.TARGETS`:
`ram`, or the chip a store in the I/O window reached (`vic`, `sid`, `colour`, `cia1`, `cia2`,
`io1`, `io2`). For an I/O store `value` is the byte stored and `old` the register as a read
just before it would have returned; SID and the expansion areas have no such read, so their
`old` is the RAM byte under them. Host writes are not logged. Each watch costs one
range check per write; stops at an address are jennings' breakpoints, not
these.

## Trace

`vagrant_moses.smc.Tracer(recorder, table, sentinel, window)` (`smc.TRACE`) adds to an
armed recorder the lift facts of a call-driven run and one record per phase
(`crates/moses-core/src/trace.rs`), fed at the recorder's decodes and at the I/O accesses the
machine makes, with no Python call per instruction. The host marks phases with `phase(kind, sp0)`
(`NONE`, `INIT`, `CALL` entered at `sp0`) from its trap.

`table` is 256 little-endian `u16`, one per opcode: address form in bits 0-3 (1-9: `zp`, `zpx`,
`zpy`, `abs`, `absx`, `absy`, `(zp,X)`, `(zp),Y`, `(ind)`), bit 4 a data read and bit 5 a store
of the form's address, bits 6-8 the register a plain store stores (A, X, Y, A&X) and bits 9-10
the bytes pushed below `sp`. `smc.trace_table()` is the C64's: a read-modify-write reads and
stores, the undocumented `NOP`s with an operand read it, and `JSR`, `BRK`, `PHA` and `PHP`
store only by their pushes (bit 5 clear), so a `JSR` is no store at its target. Each `CALL` decode (not the `sentinel`, not after `deadline`)
records the start, stack height `sp - sp0` and bank bits per pc and the edge from the previous
decode, and resolves the instruction's page-1 data addresses (`(ind)` pointer bytes, read and
store addresses in `$0100-$01FF`, as a range per pc) and store addresses from the bytes it
fetches and RAM. The next decode (or `finish()`) values the stores: the RAM byte where the CPU
does not see I/O (and at `$00/$01`), else, outside the window, the stored register.

The trace observes and never answers: every CPU or DMA access to the I/O page at
`window` (`(lo, hi)`, raw addresses, mirrors unfolded) in a phase is logged
`(addr, value, write)` with the value the machine's chips and devices returned or took, and a
write in `CALL` adds its value to the address's stored values. A host `machine[addr]`,
`io_read` or `io_write` is not logged, nor the decode's look at an instruction's bytes.
`snap()` closes a phase: its log and the RAM bytes changed since the previous snap (the first
against RAM when the trace was armed; `idx` as little-endian `u16`, and their values). `facts()` returns `Facts(starts, edges, writes, page1, heights, banks, fetches,
accesses, entries)`, ascending (heights by their 16-bit two's-complement value):

- `fetches`: per start, the opcodes fetched there (more than one at a self-modified site);
- `accesses`: `((pc, store), addresses)`, the data addresses each start read (`store` false)
  or stored (true) by its form, from its own bytes, the index registers and RAM at the decode
  (pushes and pulls are not data accesses; a read-modify-write is both);
- `entries`: per handler pc, the interrupt kinds entered there while a phase was open, as
  indices of `smc.SOURCES` with 4 for BRK (`Calls` and `Frames` report their own entries).

Starts, heights, banks, opcodes, stored values, page-1 ranges and entries are fixed-size
tables; edges and data addresses pass a two-entry cache per pc before a set.

`Tracer(..., facts=False)` keeps the log and records but no lift facts. `Tracer(...,
cycles=True)` keeps each logged access's machine cycle: `snap()` then returns `(log, idx,
vals, cycles)` and `Records.cycles` holds them (little-endian `u64`, one per log entry, empty
without `cycles`). `smc.beam_of(machine, cycles)` gives the raster `(frame, line, cycle)` of
each from `machine.beam` ([c64.md](c64.md)).

The trace reads memory through `trace::Space` (the byte the CPU reads, the RAM byte a store
left, the bank bits, whether a store reaches a device); `Sys` is the C64's. A drive attached
to the machine has its own trace over its own space, `smc.DriveTracer(machine, unit)`, with
the same `Facts` ([drives.md](drives.md#drive-smc-trace)).

## Call queue

`vagrant_moses.smc.Calls(recorder, queue, sentinel, ports, call_cycles, times, budget)` (`smc.CALLS`) runs a
queue of `(phase, pc, a)` calls (`Tracer.INIT`/`Tracer.CALL`, or packed 4 bytes per call) back
to back with no Python call per call (`crates/moses-core/src/calls.rs`). The sentinel traps
natively: it closes the returning call's record (`Tracer.snap()` and the registers, when a
trace is armed), then stores `ports["init"]`/`ports["call"]` to `$01` when it differs, starts
the recorder's calls (`begin()`, then `next_call()`), pushes `sentinel - 1` as host writes,
sets A and the pc, and starts the unit's [budget](#budget-and-outcome) (`call_cycles` is `budget.unit_cycles` when that is 0). An empty queue
stops the run; `left` counts the calls not started and `close()` closes the open record as
halted `jam` or `cycles` once the run is over. `times` (default: once each) makes each queued call that many
calls back to back, so a long run of one call is queued in constant memory.

`records()` returns `Records(origin, meta, log, log_end, idx, vals, delta_end)` as
little-endian bytes: per record `meta` `(phase, halt, a, x, y, sp, p)` (halt 0 return, 1 cycles,
2 jam), its log entries `(addr u16, value, write)` ending at the `u64` `log_end`, and its RAM
changes since the previous record (the first since `origin`, the RAM the trace was armed over)
ending at `delta_end`; `events` holds the interrupts taken inside the records ([below](#interrupt-frames)). `entries()` returns each call's `(pc, sp)` after its return frame and
`(pc, port dir, port data)`, ascending. `take()` returns `records()` and empties them, the next record's
changes then against the `origin` of the next take (the RAM the last record taken left): a
run made `Machine.run` window by window, taking the records after each, holds one window's
records and gives the records of one run. The snap compares RAM to the previous record a 256-byte
page at a time, copying only the pages that changed.

An interrupt entered inside a call (the call's phase `CALL`) is part of the call's record: its
handler returns through the sentinel, whose trap resumes the interrupted code (the call's own
return, an `RTS` to the sentinel, is told apart by the open interrupt contexts), and it is an
event of the record ([events](#interrupt-frames)); the handler's entry joins `entries()`. BRK
runs inside the context it is taken in; interrupts in an init call are not followed.
`take()` returns the events with the records.

## Interrupt frames

`vagrant_moses.smc.Frames(recorder, sentinel, budget)` (`smc.FRAMES`; the recorder needs a
`Tracer` over the same sentinel) records an interrupt-driven song's frames natively
(`crates/moses-core/src/frames.rs`, hooked at the interrupt entry in `Core::special`): one
record per interrupt, from its entry to its RTI, in `Calls`' packed form with phase `CALL`.

An entry (NMI, or an IRQ from the video chip, a CIA or the REU; BRK is no frame) outside a
frame opens a record: the tracer is synced (RAM that changed outside page 1 since the previous
frame closed sets `dirty`), the origin of the first record of a chunk is the RAM at the entry,
the pushed return address is rewritten to the sentinel through the host-write path, and the
trace phase is `CALL` at the stack pointer after the pushes. The handler's RTI lands on the
sentinel, whose trap pops the innermost context and resumes the interrupted pc; the outermost
pop closes the record (halt return, the machine's registers). An interrupt taken right after
that RTI, before the sentinel is decoded, finds the sentinel as its pushed return: it closes
the frame (registers before the interrupt) and opens the next, whose interrupted pc is the
closed frame's resume pc. Inside a frame an interrupt is an event of the record and a nested
context (`depth` contexts open above the body); a BRK outside a frame sets bit 4 of `foreign`.
RAM changes are one net delta per record; the log holds the device accesses in machine order,
nested handlers' included.

`take()` returns `Chunk(records, entries, events)` for the closed frames and empties them
(the next chunk's changes are against its own `origin`); `close()` stops recording (the closed frames stay to be taken). `open` says a frame is open, `closed` counts the frames closed,
`image` is the RAM at the first entry, `dirty` and `foreign` as above, `entries()` the handler
entries `(pc, sp)` and `(pc, port dir, port data)`. A frame still open at `close()` is closed as
halted (`jam`, else `cycles`) when the CPU jammed or a limit stopped the run, else dropped.

The exact boundary: each context counts the instructions it retires (decodes, not the
sentinel's and not interrupt-entry sequences; BRK and its handler count in the context they
run in). An interrupt is taken at an instruction boundary, so an event's `icount` is the count
of the interrupted context when it was taken; a nested handler counts only its own.

| bytes | fields | dtype (`smc.*_FIELDS`) |
| --- | --- | --- |
| event, 21 | `record` u4 (index in the chunk), `icount` u4, `pos` u4 (device accesses logged in the record before the entry, nested handlers' included), `at` u2 (handler entry), `a x y sp p` u1 (before the interrupt; `sp` after the pushes plus 3, `p` as pushed), `depth` u1 (0: taken in the body), `kind` u1 | `EVENT_FIELDS` |
| entry, 18 | `at` u2, `pc` u2 (interrupted), `a x y sp p` u1, `kind` u1, `insns` u4, `cycles` u4 (of the whole record) | `ENTRY_FIELDS` |

`kind` indexes `smc.SOURCES` (`nmi`, `video_irq`, `cia_irq`, `reu_irq`). All little-endian.

## Budget and outcome

`smc.Budget(unit_cycles, unit_insns, song_cycles, song_insns)` (0: none) limits each unit (a
call or a frame) and the whole run (the sum of its units), counting cycles from the machine's
clock and instructions from the decode counter. A unit may run exactly its limit; the next
decode that would exceed it stops the run before it executes. `Calls.outcome` and
`Frames.outcome` index `smc.STOPS` (`none`, `unit_cycles`, `unit_insns`, `song_cycles`,
`song_insns`, `jam`): the first limit that stopped the run, or `jam` when the CPU jammed. The
open unit closes as halted `cycles` (`jam` on a jam); a frame cut by a limit has its cycles
counted to the decode that hit it. The caller chooses the limits.

`vagrant_moses.smc.Scan(recorder, table, sentinel)` scans the main context of an
interrupt-driven phase from the decode after `start(frame_cycles)`: that decode's bank bits and
RAM `$0314` and `$FFFE` words, then each decode in the main context (the recorder's interrupt
contexts closed, not the `sentinel`) is counted until the first whose form address or pointer
bytes are I/O under the live bits, or which stores outside page 1 (`table` as the trace's: form
in bits 0-3, bit 4 a read and bit 5 a store of it); `result()` returns `(vector, insns, busy
frame)`.

## Known difference

The Python machine runs the deity-informant-6502 P-Code MPU (`deity_informant_6502.vm.PcodeMPU`), which re-reads an instruction's bytes
several times by its cache state. The native machine reads each byte once. The two agree
for code in RAM and ROM, and for data accesses anywhere. They differ only for an
instruction fetched from `$D000-$DFFF` with I/O mapped, where a re-read has an effect: the
open bus advances, a CIA ICR read clears, and the last value read (which an RMW
instruction writes back first) is the last byte re-read. `tests/machine_diff.py` ends its
comparison at the first such fetch.

## Verification

Run `python tools/harte_cycles.py --fetch-only` to populate the pinned CPU cases
before `pytest`. The default suite uses xdist work stealing and excludes only
the network-dependent `roms` tests. CI runs three groups on each Python version.
The regular tests enforce the branch coverage threshold. The `corpus` group runs
all decimal combinations, SingleStepTests cases and generated VICE REU programs
without tracing. The `timing` group runs separately with `-n 0` to avoid competition
with other workers. Use `pytest -m corpus --durations=15` to profile the comparisons.

`pytest` runs `tests/test_machine.py` on both backends and with each kind of SID,
`tests/test_native.py` for the Python surface and hooks, `tests/test_sid.py` for `NativeSid`,
`tests/test_clone.py` for `clone()` on both backends, `tests/test_program.py` for driver
programs and `run_forks` on both backends, `tests/test_segments.py` for the segment profiler,
`tests/test_digest.py` for `digest()`, and six differential programs per SID kind.
`tools/diff_machines.py` also clones each program halfway on both backends and checks the clone
ends as the original, compares the two backends' canonical states at points of each program,
and runs random driver programs alone and as forks on both backends. For the full gate:

```bash
python tools/diff_machines.py --programs 500 --cycles 2000000 --sid both
python tools/thread_machines.py --threads 8 --sid
python tools/vice_reu.py --programs 48 --write-fixture   # REU programs vs VICE x64sc
python tools/bench_machine.py --seconds 20
python tools/bench_forks.py --forks 4000 --frames 2
```

### Mapped CPU operands

`Tracer.track_operands()` starts fresh sets for subsequent CALL phases.
`Tracer.operands()` reports the CPU's actual data bus values and addresses
ordered within each instruction by slot. Pointer bytes precede the data
operand. Read-modify-write uses separate read and write slots. Stack
pushes and pulls are separate from operand slots. The mapping belongs to
the instruction at decode, including a store that changes the mapping.

Fetches carry address, mapping and byte. Indexed pairs carry base and index,
or the pointer address and effective address for `(zp,X)`. Optional
`track_operands((pc, addr))` samples the visible byte just before each
execution at that PC, with None where an I/O read would have side effects.

### Native instruction translations

On the native machine, `run(limit, translation=absolute_path)` loads a trusted
shared library for that run. Loading executes native code with the process's
privileges. Only use libraries you trust. The entry point has this C ABI.

```c
typedef struct {
  uint16_t pc;
  uint8_t a, x, y, sp, p;
} Registers;
typedef uint8_t (*Access)(void *, uint8_t, uint16_t, uint8_t);
uint32_t moses_step_v1(Registers *, uint8_t opcode, void *ctx, Access bus);
```

The scheduler owns opcode fetch, interrupt sequencing, bus stalls, dummy
cycles, BRK, JAM and ANE. At the scheduled execution point the translation
receives the current registers and opcode. It sets the next PC and registers,
and returns the nominal cycle count including instruction penalties.
A zero result stops the run with an error. The native scheduler determines
elapsed cycles from the instruction and machine state.

Call `bus(ctx, kind, address, value)` synchronously for each access, in order.
Kinds 0 through 5 are operand fetch, data load, data store, stack read,
stack write and indirect control read. The value argument supplies the byte
for writes. Reads return the byte. Neither pointer nor the callback may be
retained, shared between threads or used after the step returns.

### Native continuation files

`machine.state_bytes()` serializes a native machine at its current cycle.
`fresh = template.restored(data)` returns a new machine without advancing the
template or replaying the program. Use the same emulator build, clock, CIA
models, C64 and drive ROMs, native SID configuration, REU size, cartridge
and tape. Attach drives in the same order. The checkpoint carries drive
media, IEC timing, pending inputs, CPU microcycle state, RAM, cartridge
RAM and mapping, tape position, chip state and in-flight DMA.

Only load trusted files. The version and checksum detect incompatible
or damaged records. They do not authenticate files. The Python backend,
custom host SIDs, external callbacks and non-drive serial peers are outside
this format. As with clone(), reattach hooks and arm fresh logging,
watchpoints and profiling on the returned machine.
