# 1541, 1571 and 1581 drives

Native Commodore 1541, 1571 and 1581 drives in `moses_core::drive`, run on jennings' shared
wires: as a peer of the C64 on `moses_core::bus::Bus`, or alone with the host end of the
serial bus through `vagrant_moses.drive.Drive`.

## On a C64

```python
from vagrant_moses import kernal
from vagrant_moses.drive import Disk, disk_of
from vagrant_moses.machine import Machine

m = kernal.boot(Machine())                     # native backend, real ROMs
m.attach_drive(8, "1541", Disk(tracks))        # rom=None: the DOS ROM
kernal.type(m, 'LOAD"$",8\r')
m.run(m.cycle + 3_000_000)                     # the drive runs alongside
m.drives, m.iec_low                            # [8]; lines held low, one bit per line
m.drive_read(8, 0x77, 2); m.drive_write(8, addr, data); m.drive_cpu(8)
disk_of(m, 8)                                  # the disk as it now is
m.set_bus(rise_us=0.5)                         # released CLK, DATA, SRQ rise for 0.5 us
```

- `attach_drive(unit=8, model="1541" | "1571" | "1581", disk=None, rom=None)` puts the drive on the
  machine's `Bus` (`moses_core::bus`), the C64 leading and catching the drives up at least
  once a frame and at every serial bus access. The drive runs as from the machine's cycle 0,
  so its first run catches it up (DOS boots). Several units may be attached.
- With a drive attached, `run(limit)` stops at the first decode with `cycle >= limit`, the
  CPU at an instruction boundary, whatever `boundary=` says, so `run(m.cycle)` changes
  nothing. A stop (a trap setting `m.stop`, a call's return, a recorder deadline) ends the
  run at that decode, as without drives, the drives at the same time. Native backend only:
  the Python `Machine` raises `NotImplementedError`.
- `clone()` copies the bus too (`Bus::fork`): each drive (`Drive::fork`: ROM, memory map,
  mirrors, CPU, RAM, chips, mechanism, its disk with the head, motor and any byte in
  flight, faults) on new wires loaded with the old wires' state (`Wires::save/load`: every
  source's drives with their history, the gates, clocks and rise times), and the C64's
  side of the lines (the lines it holds, SRQ as it last looked). The clone and the
  original then run cycle-identically and apart. A drive's trace, smc trace and read log
  start off in the clone. Refused while the machine runs or the SMC recorder is armed, as without
  drives.
- `digest()` and `canonical_state()` cover the bus after the C64's memories
  ([native.md](native.md#digest)); with a drive attached they are refused while the
  machine runs, a hook's call included.
- CIA 2 port A drives ATN (PA3), CLK (PA4) and DATA (PA5) through inverters and reads
  CLK (PA6) and DATA (PA7). Without a drive the C64 reads its own lines back, as VICE does,
  on both backends. CIA 1's FLAG takes SRQ's falling edges: at reads of its ICR and, while
  FLAG's interrupt is enabled, at each instruction start it takes every fall the wires hold
  since it last looked (`Wire::edge`), so pulses between looks are not lost.
- `set_bus(rise_us=0.0)` makes released CLK, DATA and SRQ read low `rise_us` longer, for
  every source, on the bus now and on drives attached later (`bus_rise_us` reads it).
- `run_until_lines(lines, limit)` (`lines` a mask or line names) runs until the wired
  level of one of those lines changes, or the first instruction start at or after cycle
  `limit`: `(reason, cycle, low)`, `reason` `"changed"`, `"stopped"` (a hook stopped the C64
  first) or `"limit"`, `cycle` the C64's,
  `low` the lines held low. It is jennings' `System::run_until`: the C64 stops at its
  first instruction start at or after the change, and every drive before its first
  instruction starting there. Drives on a C64 hold no private lines but their halt lines
  (below), so nothing but the lines asked for and a [drive stop](#drive-stops) (`"stopped"`)
  stops it. `drive_wd(unit)` gives a 1581's WD1772 counters, or a
  1571's WD1770's (as `Drive.wd`). `drive.motor_on(machine, unit)` is whether the spindle
  motor of any model is on.
- `smc.DriveTracer(m, unit, table=None, sentinel=0xFFF0, sp0=None)` (`smc.DRIVES`; see
  [Drive smc trace](#drive-smc-trace)) traces that drive's CPU.
- `drive_breakpoint(unit, addr)` and `drive_watchpoint(unit, lo, hi, ...)` stop a run at
  that drive's CPU ([Drive stops](#drive-stops)); `drive_step(unit)` and
  `run_until_drive(unit, cycle)` run it an instruction, or to one of its cycles, and stop
  there ([Drive steps](#drive-steps)).

### Drive smc trace

`vagrant_moses.smc.DriveTracer(machine, unit, table=None, sentinel=0xFFF0, sp0=None)` gives
the lift facts of the CPU of the drive attached as `unit`: `facts()` returns the same
`smc.Facts` as `smc.Tracer.facts()` does for the C64's CPU ([native.md](native.md#trace)),
of every instruction the drive starts from the next on, in the drive's address space, with
no Python call per instruction. It is the C64 trace's `Tracer` (`trace.rs`), fed between
the drive's instructions (`Drive::smc_trace`), so starts, edges, stored values, page-1
ranges, heights, fetches, accesses and entries mean what they mean there:

- `table` is the per-opcode table (default `smc.trace_table()`); `sentinel` is not traced
  (`$FFF0`, where `Drive::call` returns, by default).
- It needs no `smc.Recorder` and runs in the call phase from arming, heights against `sp0`
  (default the drive's stack pointer then). `phase(smc.Tracer.NONE)` pauses it and
  `phase(smc.Tracer.CALL, sp0)` resumes it against a new `sp0`.
- A drive has no bank bits: `banks` is `[0]` at every start. A store reaches RAM through
  the drive's RAM and its mirrors (valued from the RAM cell after it), else a register of a
  VIA, CIA or disk controller (valued, for a plain store, by the register stored, as an I/O
  store outside the C64 trace's window). No I/O access is logged; there are no records.
- `entries` holds 2 (`cia_irq`, any IRQ of the drive's chips) or 4 (BRK) per handler pc.
- `facts()` values the last instruction's stores from memory now; `disarm()` drops it all;
  `armed` says whether one is armed. Each unit has its own, armed and disarmed apart.
- Disarmed it costs a branch per drive instruction; armed or not it changes nothing the
  drive does. `clone()` is allowed while armed, and the clone's drives start untraced.

`Machine.drive_smc_trace(unit, table, sentinel, sp0)`, `drive_smc_phase(unit, phase, sp0)`,
`drive_smc_facts(unit)` (as `smc_trace_facts`), `drive_smc_armed(unit)` and
`drive_smc_disarm(unit)` are its native calls.

### Drive stops

The C64's breakpoints and watchpoints ([native.md](native.md#watchpoints)), set on the CPU
of the drive attached as `unit`. Each unit has its own, numbered apart from the C64's:

```python
b = m.drive_breakpoint(8, 0x0500)              # id; drive_clear_breakpoint(8, b)
w = m.drive_watchpoint(8, 0x0510, 0x0510, "w", value=None, mask=0xFF, changed=False,
                       dummy=True)             # as watchpoint(); drive_clear_watchpoint(8, w)
m.drive_breakpoints(8), m.drive_watchpoints(8) # Breakpoint, Watchpoint lists
m.run(limit)
m.last_stop                                    # Stop(..., unit=8)
m.pending_hits(8), m.pending_break(8), m.drop_hits(8)   # unit=None: the C64's
```

- A breakpoint stops the drive before the instruction at `addr`, `Stop.cycle` the cycle it
  starts on in the drive's clock (`drive_cpu(unit)[6]`, counted from the machine's cycle
  0). A watchpoint hit stops it after the instruction making
  the access, before the next, `Stop.cycle` the access's bus cycle. Hits, the breakpoint
  owed behind them, `pending_hits(unit)`, `pending_break(unit)` and `drop_hits(unit)`
  behave as the C64's. `Stop.chip` names what the access reached, a name of
  `machine.DRIVE_CHIPS` (`ram`, `via1`, `via2`, `cia`, `wd` for the 1571's WD1770 or the
  1581's WD1772, `rom`, `open` for an address nothing decodes); `Stop.unit` is the unit
  (`None` for the C64's stops).
- A stop ends the run with the whole machine at one moment: with `tau` the time the drive
  stopped at (its instruction start), the C64 stops at its first instruction start after
  `tau`, `m.cycle - 1` its decode: `cycle(previous start) <= tau < cycle(m.cycle - 1)` on
  the common clock, an interrupt sequence the C64 entered between them included. Every
  other drive stands before its first instruction ordered after the stop: it starts after
  `tau`, or at `tau` on a unit attached later. So the C64 is within one instruction (or
  interrupt entry) of the stop, each other drive within one of its instructions.
- Stops on the C64 and on drives come in time order: of the C64's stop (its decode) and a
  drive's (its instruction start), the earlier ends the run; on a tie the C64's, then the
  drives in attach order. The next run delivers the other at once if it is still due.
- `run_until_lines` ends at a drive stop with `"stopped"`, its `cycle` `m.cycle - 1`.
- A stop changes nothing the machine does: run on after a stop, with the stops cleared, the
  machine reaches the same state (`digest()`) as one never stopped. Stops met never change
  nothing at all.
- `clone()` at a stop gives a machine that runs on as the original: it carries no
  breakpoints, watchpoints or pending hits (as the C64's), only where each drive stopped,
  so stops set again on the clone stop it where they stop the original. Clone with no hit
  pending (`pending_hits(unit) == 0`) for the clone to replay every stop.
- Setting or clearing a drive stop is refused (`RuntimeError`) from a hook while the machine
  runs; the run fences on the stops set when it starts.
- A replay from an earlier checkpoint to the C64 cycle a drive stop left (`run(m.cycle)`)
  does not reproduce the stop: the C64 ends at an instruction start after the drive's,
  so the drives run on to the C64's time. A clone taken at the stop is a valid replay start;
  to land on the stop from earlier, set the same stop again and run, or run to the stop's
  drive cycle ([Drive steps](#drive-steps)).

How: a drive's run checks its stops at each instruction start (`Watchpoints::start`, as
the C64's decode does), and steps its CPU through `WatchBus`, which reports each data
access on its bus cycle (`jennings_core::device::access_offset`); the drive's chips report
dummy accesses as they see them. A stop flips the drive's halt line (`iec::halt(slot)`) on
its instruction start's cycle and ends the drive's catch-up; the bus run watches the halt
lines of the drives with stops set as `run_until` watches lines, so the C64 stops at its
first instruction start after the flip and every other drive is caught up to it, as for a
line change. When the run ends the flip is taken back (`Wire::schedule`), so the wires keep
no trace of it. A run starting with a drive behind the C64 (after its stop) first brings
each drive up to the C64 an instruction at a time in start order, checking its stops
(`Bus::settle`). The drives already run in lockstep with the C64, caught up at every C64
instruction start, so stops add no catch-ups. With no stop set on any drive nothing
changes: the drive's run loop without them (`Drive::run_with::<false>`) and the bus run
watching the C64's STOP line alone are as before.

### Drive steps

```python
m.drive_step(8, limit=None)      # Stop("step", pc, ..., cycle, unit=8): the next instruction
m.run_until_drive(8, cycle, limit=None)   # "reached", "stopped" or "limit"
m.pending_step(8)                # the drive cycle a step or run waits for, or None
m.drive_history_arm(8, limit=4096); m.drive_history(8, take=False)  # [Instruction, ...]
m.drive_history_armed(8); m.drive_history_disarm(8)
```

- `drive_step(unit)` runs until that drive's CPU starts its next instruction, and stops
  there as a [drive breakpoint](#drive-stops) does: the drive before the instruction, the C64
  at its first instruction start after it, every other drive within one of its
  instructions. It returns the stop the run ended at (`last_stop`): `Stop.reason` `"step"`,
  `pc` and `cycle` the instruction start's (`drive_cpu(unit)[0]` and `[6]`). From a drive
  stopped at a stop it runs the instruction stopped before; from one not stopped (after a
  run without stops), the instruction it stands before.
- An interrupt the drive takes is entered by the step of the instruction it follows: a
  drive's CPU (jennings' `Cpu::step`) runs the interrupt sequence in the step of that
  instruction, and has no instruction start between them, where the C64 stops at the
  sequence as at a decode of its own. The step then stops at the handler's first
  instruction with `Stop.reason` `"interrupt"` (an IRQ or NMI; a BRK is an instruction, its
  step `"step"`), its cycle the instruction's cycles and the sequence's 7 after the last.
- `run_until_drive(unit, cycle)` runs until the drive stands at its first instruction start
  at or after its own cycle `cycle` (`drive_cpu(unit)[6]`), stopped there as a breakpoint
  there stops it: `"reached"`. `cycle` before the drive's is refused (`ValueError`);
  at it, the run stops at once where the drive stands.
- A step and a run to a cycle wait for their instruction start (`pending_step(unit)`, its
  cycle) until a run reaches it. A stop met first, of the C64's or any drive's, in time
  order as [stops](#drive-stops) come, ends the run there (`drive_step` returns it,
  `run_until_drive` gives `"stopped"`), as does the C64 reaching `limit` (the first decode
  at or after it, as in `run(limit, boundary=True)`: `None`, `"limit"`); the next run of any kind, a
  plain `run` included, stops at the instruction start waited for. `drive_step` with a step
  waiting runs on to it rather than wait for another; `run_until_drive` replaces what
  waits. `drop_hits(unit)` drops it with the hits. Use `drop_hits(unit, brk=False)`
  to discard only the hits, preserving the breakpoint and goal. Use
  `drop_hits(unit, hits=False)` to cancel the breakpoint owed and the goal while
  keeping queued hits in order.
- With hits waiting or a breakpoint owed where the drive stopped, a step delivers them
  first, one stop a call, the drive not moving (they stand at its instruction start, before
  the next), and runs it on the call after the last: `drop_hits(unit)` first steps at once.
  Where a hit or breakpoint stops the drive at the instruction start a step or run waits for,
  that stop is the one reported, and the step or run is done (`pending_step(unit)` `None`).
- A step's or run's stop is a drive stop: `Stop.unit` the drive's, it changes nothing the
  machine does, a clone taken there replays the original, and `run_until_lines` ends there
  with `"stopped"`. Stepping a halted drive (`Drive.call`'s return) is refused
  (`RuntimeError`), as are both from a hook while the machine runs; a clone carries no step
  or run waiting.
- Replay to a drive stop: from a checkpoint (a clone) taken before it, with no hits waiting,
  `run_until_drive(stop.unit, stop.cycle)` stands the machine where the stop stood it, the
  same `digest()` as the original at the stop and as a clone taken there; `last_stop` is
  the step's.
- `drive_history_arm(unit, limit)` records the latest `limit` instruction starts the drive
  runs, for stepping back (replay from a checkpoint to the cycle before): `drive_history`
  gives them oldest first as `machine.Instruction(cycle, pc, a, x, y, sp, p, bytes)`, the
  registers as the instruction started and `bytes` the three bytes from `pc` on. An
  instruction a stop or step parks the drive before is recorded once, when it runs: the
  rows are the instruction starts the drive ran, the one it stands at not yet among them.
  It is the history the [binary monitor](binmon.md) serves (`Drive.history`, armed by a
  monitor client while connected and restored to its prior depth on exit); a re-arm starts afresh, a
  clone starts unrecorded. It changes nothing the drive does.

How: a step or a run to a cycle sets a goal on the drive (`Drive::step`, `Drive::until`),
checked at each instruction start with its breakpoints (`DriveCore::run_with::<true>`), so
the drive counts as one with stops set and the run fences on its halt line as for a
breakpoint; the goal is cleared where it is met. Nothing is set per address. With no goal
the drive runs as before.

## Standalone

```python
from vagrant_moses.drive import Disk, Drive, Track

d = Drive("1541", unit=8, disk=Disk({(0, 36): cells}))  # rom=None: the DOS ROM
d.run(1_000_000)                  # drive cycles, to the next instruction boundary
d.set_lines(atn=True)             # True: the host pulls the line low, now
d.set_lines(at_us=d.now_us + 3.25, clk=True)            # or at a time, to the nanosecond
d.schedule_lines([(t0, "srq"), (t0 + 0.7, ())])         # the host's changes from now on
d.lines, d.lines_at(t_us)         # {"atn": False, ...}: True while a line is high
d.host_lines, d.drive_lines       # what each side holds low
d.run_until_low(WATCHED_MASK), d.lines_low, d.set_host_low(1 << LINES["atn"])  # int masks
state = d.save(); d.load(state)
d.disk()                          # Disk: the tracks given and every track written

bus = Drives([Drive("1541"), Drive("1571", unit=9)])   # one bus, in lockstep
bus.run_until("data")             # until any drive changes a line it drives
```

- `Drive(model="1541" | "1571" | "1581", unit=8..11, disk=None, rom=None, expansion=(),
  trace=False, wd=None, rise_us=0.0, jitter_us=0.0, seed=0, sensor_edge=SENSOR_EDGE,
  cia_delay=0)`. `rom=None` fetches the DOS ROM through `roms.drive_rom(model)`
  (VICE's `dos1541-325302-01+901229-05.bin`, `dos1571-310654-05.bin` or
  `dos1581-318045-02.bin`, SHA-256 checked, cached, never in the repository). `expansion` adds RAM at `[lo, hi)` spans (`hi` 0 for
  `$10000`); a span in ROM space covers whole 4 KiB pages. A span `(lo, hi, size)` holds
  `size` bytes repeated over it (nybulah's form), as an `"alias"` fault (below) that
  `clear_faults` keeps; a `size` covering the span is plain RAM.
- `pc a x y sp p` read and set the CPU; `peek/poke` and `read(addr, n)/write(addr, data)`
  go through the drive's memory map (a write to a register has its side effects, a read
  none). `cpu_read(addr)` reads as the CPU does now, with a register's side effects
  (clearing a 6522 flag, taking a WD1772 byte, counting an early status read).
- `call(addr)` runs from `addr` with `$FFEF` pushed (`RETURN_TRAP` `$FFF0`); its `RTS`
  halts the CPU (`halted`); `run_until_halted(budget)` runs to that.
- `reset()` pulses RESET: the CPU from the reset vector, the VIAs, 6526 and WD1770 reset,
  the cycle count kept. The bus's RESET line is not sensed; the embedder calls it.
- `halftrack` reads and places the head.
- `sensor_edge` (settable, kept by `save`): the 1571's track 0 sensor covers halftracks up
  to it, VIA1 PA0 reading low while `halftrack <= sensor_edge`. `SENSOR_EDGE` (5, the
  default) is the last of `SENSOR_EDGES` (`range(2, 6)`, the edges DOS's track 0 rule
  allows); `SENSOR_STUCK_ON` (84) covers every halftrack and `SENSOR_STUCK_OFF` (-1) none,
  as nybulah's `simdisk.Mechanism(sensor_edge=)`. Other values raise `ValueError`. The
  1541 has no sensor; the value is kept but nothing reads it.
- `trace=True` (or `set_trace(True)`) records, for `take_trace()`, numpy record arrays:
  `inst` (`cycle pc a x y sp p`, each instruction as it starts), `access` (`cycle addr
  value write dummy`, each access to a chip register or unmapped I/O), `lines`
  (`cycle low`, the bus after each change, `low` one bit per line number) and `mech`
  (`MECH_DTYPE`: the 1541/1571 read chain, `MECH_BYTE` with the byte's media time in
  `t0 == t1` and `MECH_SYNC` with its start, end and run of ones; times in media
  microseconds). `drive.log_bytes(mech)` returns the latched bytes and their times.
  `drive.true_syncs(mech, data)` locates the first contiguous copy of the capture
  and returns the internal sync byte offsets and run lengths in bits. It raises
  `ValueError` if the capture is absent.
- `run_until(lines_change=WATCHED, limit=1 << 62, until_us=None)` runs until the drive changes a line it
  drives among `lines_change` (a mask or names; ATN, CLK, DATA and SRQ by default), its
  acknowledge included, and stops at the instruction boundary after it (a 6526 serial port's
  edge, which no access makes, included, whether the run is fenced by `until_us` or stepped
  with a small `limit`); or until a `call`
  returns, or `limit` drive cycles pass. Host changes never stop it, but an acknowledge
  following an ATN edge the host scheduled into the run is the drive's own change. It runs at least
  one instruction unless halted or `limit` is 0, and returns `(reason, cycle, lines)`:
  `"changed"`, `"halted"`, `"limit"` or `"until"`, the drive's cycle count and `lines`.
  With `lines_change=()` only a halt, the limit or `until_us` stops it; a `call` resuming
  a halted drive is never a change. `until_us` (below, Timing) stops it before an
  instruction that would reach the wires at or after that time.
- The int-mask calls skip the names for a host that polls the bus per bit: bit
  `LINES[name]` is a line held low. `run_until_low(mask=WATCHED_MASK, limit, until_us)`
  is `run_until` returning `(reason, cycle, low)`, `lines_low` is `lines` and
  `set_host_low(low, at_us=None)` holds exactly `low` and releases the rest. `Drives`
  has all three.
- `lines_low_at(at_us)` is `lines_at` as an int mask of the lines low (`Drives` has both).
- `wait_low(mask, low, limit=1 << 62, until_us=None)` runs every drive on the bus until
  the lines in `mask` read `low` held low as the drive sees them, rise included, and
  returns `(reason, cycle, lines low, at_us)`: `"reached"`, `"halted"`, `"limit"` or
  `"until"`, the lines as read at `at_us`. A drive's own change is read at the boundary
  after it; a level a host change or a rise brings is read at its time, with the drives
  stopped before it as `until_us` stops them, so `at_us` may be past `now_us`.
  `settled_us` is the time from which nothing already on the wires, made or scheduled,
  rise included, changes a line (no earlier than `now_us`).
- `cia_delay` (settable, kept by `save` and `reset`, 0 to `CIA_DELAY_MAX`): the 1571's
  6526 and the 1581's 8520 serial port start latency, nybulah's `Cia.delay`. In output
  mode a byte written to SDR with the shifter idle, or pending when CRA turns output on,
  starts (CNT's first fall) at the first timer A underflow after cycle `c + delay`, `c`
  the write's cycle, instead of after `c`; a byte written while one shifts still starts 16
  periods after it. The 1541 has no CIA; the value is kept but nothing reads it.
- RAM faults, for drive RAM testers (nybulah's `ramtest`): `add_fault("stuck", addr,
  mask, value)` makes reads of `addr` give `v & ~mask | value & mask`;
  `add_fault("coupling", aggressor, bit, victim)` makes a write raising `bit` at the
  aggressor (`value & bit` set and `old & bit` clear) set `bit` at the victim once the
  aggressor write has landed (a write leaving it set, or clearing it, does nothing);
  `add_fault("alias", lo, hi, backing)` makes `[lo, hi)` hold `backing` bytes repeated,
  a write landing on every copy, the copies taking the first `backing` bytes when it is
  added. `clear_faults()` takes them off; `faults` lists them (`FAULTS` the kinds and
  arguments). Faults sit on RAM cells (drive RAM and expansion RAM, by the address the
  cell is at, so a 1541 fault at `$0642` acts at `$2642` too), and other addresses raise
  `ValueError`. They act on the CPU's data and stack accesses, `peek`/`poke`,
  `read`/`write` and `cpu_read` alike, as nybulah's faulty drives did; opcode and operand
  fetches read the cells as stored. `save` keeps them, the RAM as stored.
- `hz` is the CPU clock (the 1571's follows VIA1 PA5, the 1581 runs at 2 MHz).
- `bumps`, `inner_stops`, `underruns` and `writing` count the 1541/1571 mechanism's steps
  against the outer and inner stops and write-mode byte boundaries with no VIA2 port A
  write since the last (armed by a port A write while writing, disarmed by a PCR write),
  as nybulah's `simdisk` does.
- 1571: `wd` shows the WD1770 by the 1581's names: `command` (the last written, None
  before one; a reset writes Force Interrupt), `violations` (accesses by an instruction
  at an address ending %00, as `simwd71` counts them), `track`, `sector`, `data`, `busy`
  and `status` (register 0 as read now). The 1581's other names are absent
  (`AttributeError`), as is every name on the 1541.
- 1581: `wd` shows the WD1772 as nybulah's `simwd.Wd` does (`cylinder`, `head`, `track`,
  `sector`, `busy`, `motor`, `changed`, `pulses`, `bumps`, `inner_stops`, `violations`,
  `early`, `drq_slack`, `drq_wait`; `write_protect`, `drq_slack` and `drq_wait` settable),
  its pending events run first; `cylinder` may be set too, placing the carriage as
  `simwd.Wd(cylinder=)` does. `insert(disk_or_None, changed=True)` swaps the disk,
  latching /DISK CHNG.
- `insert(disk)` on the 1541/1571 takes a `Disk` (or a tracks dict), its tracks, rpm,
  wander, seed and tab replacing the old disk's; they have no disk change latch and
  `changed` is ignored. `None` raises `ValueError`.
- `set_track((side, halftrack), Track)` replaces one halftrack's cells (on the 1581
  `set_track((cylinder, head), MfmTrack)`, no longer than the disk's longest track) in
  place: the head, motor, stepper and counters are kept, and the track reads as given from
  then and joins `disk()` and `save()`.
- Media swaps take effect at the drive's current cycle. The read chain is run up to it on
  the old cells first; from then the head reads the new cells from the one at the same
  angle of the turn, its shift register, bit count and SYNC state kept, so a byte being assembled ends with bits from both. In write
  mode the write goes on into the new cells. On the 1581 a new track of another length over
  the head re-finds the next byte boundary, as a disk insert does.

### Timing

The drive leads a jennings system on timed wires ([jennings
multicpu.md](https://github.com/anarkiwi/jennings/blob/main/docs/multicpu.md#timed-lines)):
the drives are its cores, the host a source that is not a core, and a last core clocked at
1 GHz that never runs makes the ticks nanoseconds (a core's own clocks must all keep its
access point on a tick). Times are microseconds from the drive's cycle 0 (`now_us`).

- Every drive's port accesses, its 6526/8520's output edges and its SRQ samples land mid
  cycle, at `(n + 0.5)` cycles (`set_access(core, 1, 2)`): 0.5 us at 1 MHz, 0.25 us at
  2 MHz. `lines` and `host_lines` are the bus as the drive's current cycle samples it.
- `set_lines(at_us=None, **lines)` changes the host's lines now (the drive's next
  instruction start) or at `at_us`; `schedule_lines(changes, after_us=None)` replaces the
  host's changes after `after_us` (now) with `(time_us, lines held low)`, each the whole
  set the host holds from then. A change before the host's last change of a line lands on
  it. `lines_at(t_us)` is the bus at a time as the wires know it now, with the changes of
  SRQ and DATA each drive's 6526/8520 serial port makes before `t_us` that its run has
  not reached yet (after `run_until(until_us=t)` no instruction touches a chip before `t`).
- `rise_us` (settable): released DATA, CLK and SRQ read low that much longer, for every
  source, host, drive and acknowledge alike; ATN has none. Off (0) by default.
- `jitter_us`, `seed` (`set_jitter`): VIA1 port B's bus reads (the 1581's 8520 port B)
  sample at a uniform offset in `±jitter_us`, drawn per line read from the seeded
  generator kept in the state. Off by default.
- The ATN acknowledge is a jennings gate, so DATA follows the host's ATN at its edge, the
  CPU halted or busy: on the 1541/1571 DATA is held while ATN and ATNA (PB4) differ. The
  1581 holds DATA while ATNA and ATN are both set; the gate follows the slot's `ACK` line,
  which the host holds while ATN is released and the 1581 while ATNA is clear.
- The 6526/8520 serial port, as an input, shifts DATA in at each SRQ rise its per-cycle
  samples see, walked edge by edge since its last look (`Wire::edge`): a pulse between CPU
  accesses shifts in if a sample point falls inside it. ATN's edges into CA1 or the 1581's
  FLAG are walked the same way.
- `run_until` is jennings' `System::run_until` on private lines: each drive also holds
  copies of the CLK, DATA and SRQ it drives (its acknowledge included) and a halt line
  that flips each time a `call` returns, and moves neither when `halted` is set nor when
  the CPU resumes; lines only it drives and nothing reads.
- `save()` covers every drive, the host's lines and schedule, the gates, the rise time
  and each drive's jitter setting and generator.
- `run_until(until_us=t)` stops before the first instruction that would reach the wires
  at or after `t`, so a forward `set_lines(at_us=t)` or `schedule_lines` from `t` is seen
  by every access from then. Each instruction start samples SO and its last cycles poll
  IRQ and make its stores, so the drive stops at the last instruction boundary `b` from
  which the next instruction's last cycle reaches the wires (its access point) before
  `t`: every access, poll and sample made is before `t`, and the access point of the next
  instruction's last cycle (its `span` cycles from `b`, a page crossing and a taken
  branch counted) is at or after `t`. An interrupt sequence reaches no chip, so it
  does not count. Up to 24 us before `t` it runs as `run`; from there one instruction at a
  time. On a bus of several drives each follower catches up to the leader
  one instruction at a time, subject to the same deadline, so no
  drive reaches the wires at or after `t`. A time already reached returns `"until"` at
  once. A host change set before the drive's time stays out of this contract: it is put
  on the wires and seen by the accesses after it, but the accesses already made did not
  see it.

`Drives(drives, rise_us=None)` joins drives, each alone on its bus, onto one bus from
their cycle 0, the first leading, the others caught up before each of its instructions;
they keep their jitter and share the first's rise time unless `rise_us` is given. `run`,
`run_until` (stopping on any drive's change or halt; `limit` and the cycle the leader's),
`set_lines`, `schedule_lines`, `lines`, `host_lines`, `now_us`, `rise_us` and
`save/load` act on the bus; each `Drive` still runs alone (`run` in its own cycles, the
others to the same time; `run_until` watching only it).

### Host programs

`run_host(ops, n, data=None, *, budget, limit, cut, follow, stamps, clock_hz, sync,
resume, after)` on `Drive` (leading) and `Drives` runs an adapter's timed loop natively:
`ops`, one byte's operations (`(op, a, b, c, d)` rows, missing operands 0, or a
`vagrant_moses.hostprog.OP_DTYPE` array), runs `n` times in one call. It knows no
protocol; xumer's loop tables (fixed offsets from each detection, polled waits) are
written in it directly.

Time is counted in whole adapter clocks (`clock_hz`, 16 MHz by default) from the
transfer's origin, the host's time at its first call. The host keeps `mark`, the last
detection (t = 0), and `h`, its own time. A clock becomes a wire tick (ns) only where it is
used, rounded to the nearest, so strides never drift. Every read (a poll, `GET`,
`EXPECT`) sees the bus as it was `sync` clocks before its instant: an edge is first seen by
the first poll at or after the edge plus `sync`. Before an output or a read, the drives
run up to its instant, the first drive of the bus stopping before any instruction that
would reach the wires at or after it (the others catch up with it).

Before each byte the accumulator is `data[i]` (0 without `data`); after its last op its low
byte is the byte received. Masks are `LINES` bits; a line held low reads 1.

| Op | `a` | `b` | `c` | `d` | Meaning |
|---|---|---|---|---|---|
| `WAIT` | mask \| low << 8 | first | period | polls \| `CONT` | poll at `mark + first`, then every `period` clocks, until the lines in mask read `low` held low; that poll becomes `mark` and `h`. At most `polls` polls (0: no bound), else `"timeout"`. With `CONT` the last wait's grid and count go on (`first` unused): "released, then asserted" is two rows |
| `AT` | clocks | | | | `h = mark + a`; earlier than `h` is `"late"` |
| `MARK` | clocks | 0 or 1 | | | 0: `mark += a`, a byte's stride; 1: `mark = h + a` |
| `OUT` | lines held | lines released | | | one output at `h` |
| `PUT` | line mask | `bit \| inv << 8` | | | at `h`, hold the line iff bit `bit` of the accumulator xor `inv`, else release it; one output |
| `GET` | line mask | bit | | | sample the lines (any held low: 1) into bit `bit` |
| `EXPECT` | mask \| low << 8 | | | | `"expect"` unless the lines read so |
| `IDLE` | cycles | | | | run the drives `a` of the leader's cycles; nothing when all are halted |
| `STOP` | mask | value | value | value | if the accumulator masked is a value, the byte ends here, complete, and the call stops with `"match"` |

`hostprog.prepare(ops)` normalises a table once, for a table run many times.
`hostprog.wait(mask, low, first, period, polls, cont)`, `hostprog.expect(mask, low)` and
`hostprog.stop(mask, *values)` build the rows that pack operands. The accumulator keeps 16
bits: `data` holds each byte's low 8, `words` (uint16) all 16, for a flag sampled beside
a byte.

Between polls the drives run natively until a line of the mask changes; the polls they
passed are read from the wires. A wait's drives may so finish the instruction in which the
change came: an output placed before its end lands at its time on the wires, after that
instruction's own accesses.

The result (`HostResult`) has `why`: `"done"`; `"halted"` (an unbounded wait cannot be met,
every drive halted); `"budget"` (one wait ran more than `budget` of the leader's cycles);
`"cut"`; `"timeout"`; `"late"`; `"expect"`; `"match"` (a `STOP`, its byte done); or `"limit"` (`limit` of the leader's cycles ran
in this call: pass the result as `resume` to go on). It also has `data` (the bytes
completed, `done` their count), `host_low` (the lines the host holds at the end),
`releases` (per line, times the host released it), `cycle` (the leader's), `h_us` and
`mark_us`, and with `stamps=True` `stamps` (the leader's cycle as each byte completed) and
`marks_us` (each byte's `mark` then: its detection).
`state` has `pc` (the op a stop was at), `mark`, `h`, `polls` and `last_poll` in clocks, and
`last_poll_us`. A wait that runs out of polls leaves the drives before any instruction that
would reach the wires at or after its last poll's read, as before an output.

- `after=result` starts this table at that result's time, mark and held lines: a header
  call (go, the SYNC wait, found) then the burst's body, or SYNC slices looped from Python.
  `resume` and `after` exclude each other. Without either, `at_us` (default: now) is the
  origin, and the host starts with the lines it holds then. An origin behind now
  returns `"late"` if a drive has already sampled the bus at or after that time.
- `cut=(byte, outputs)`: from the start of that byte of the transfer (0: armed from the first
  op), `outputs` more outputs are made and the next is not; `cut_ops` counts those made.
- `follow=[(when, then), ...]`: whenever the host holds a line of `when`, it also holds
  `then` (an idle peer answering ATN with DATA). `host_low` includes them.

One call replaces a host loop's crossings into the native drives, several per byte, with one
per burst. `tests/hostref.py` steps the same tables poll by poll over `run_until`,
`set_host_low` and `lines_low_at`; the drives run the same instructions and accesses under
both.

## Rust

`Drive::new(model, rom, unit, disk)` (`Drive::with_expansion` adds RAM spans) implements
`bus::Peer`: `clocks()` (`[1 MHz]`; the 1571 `[1 MHz, 2 MHz]`; the 1581 `[2 MHz]`),
`connect(wires, index)`, `core(index)` and `watch` (for `Bus::run_until`).
`Drive::with_media` adds a 1581's `MfmDisk` and `WdConfig`. `save/load`, `reset`, `peek/poke`, `call`, `disk()`, `cpu/cpu_mut`
work on it directly, as do `add_fault(Fault)`, `add_mirror`, `clear_faults`, `faults`
(`drive::faults`), `cia_delay`/`set_cia_delay`, `next_span` and the smc trace
(`smc_trace(table, sentinel)`, `smc_tracer`, `smc_facts`, `smc_disarm`); `drive::standalone::Standalone` is the runner the Python class wraps:
`Standalone::join(drives, rise_us)`, `run_drive`, `run_until_of(watch, mask, limit)`,
`run_until_at(watch, mask, limit, until)` (`Stop::Until`),
`set_line(line, low, at)`, `schedule(after, changes)`, `bus_low/host_low(tick)`,
`set_rise`, `set_jitter`, in nanosecond ticks. `Bus::with_rise` and `Bus::set_rise` set an
attached bus's rise time. `Bus::fork` copies a bus between runs, each peer by `Peer::fork`
and `Peer::rejoin` (a `Drive` by `Drive::fork`); `Bus::canon(core, out)` and `Drive::canon`
are their canonical bytes for a digest.

## Tracks

`Disk(tracks, rpm=300.0, seed=0, write_protect=False, wander=(0.0, 1.0),
index_fraction=INDEX_FRACTION)` holds `{(side, halftrack): Track}`;
`Track(cells, weak=None)` is one revolution of 0/1 cells from the index, `weak` the cells
that read at random (from `seed`). Track `n` is halftrack `2n`. A halftrack never given
reads as seeded noise, one revolution at its zone's density. A cell passes the head at
`floor(turns * n + 1e-6)`, `turns = rpm * t / 60e6`; the byte boundary after cell `k`
comes at `ceil((k / n) * 60e6 / rpm)`. Entering write mode resamples the track to the
density VIA2 PB5-6 selects (`round(60 * bit_rate(zone) / rpm)` cells, `bit_rate(zone) =
16e6 / (4 * (16 - zone))`). `Disk.from_image`/`to_image` and `MfmDisk.from_image`/`to_image`
convert disk images ([images.md](images.md)). `tests/gcr.py` builds GCR tracks and whole
1541 disks for the tests.

Media time is kept in microseconds as an f64, as nybulah does: with `wander = (amp,
period)` the spindle turns `(rpm * t + amp * (1 - cos(w t)) / w) / 60e6` times by `t`,
`w = 2 pi / (period * 1e6)`, and the time of a turn count comes back by four Newton steps.
The CPU's cycles map to media time through the drive's clock, so the 1571's switches
between 1 and 2 MHz (VIA1 PA5, from the cycle after the write) keep the disk's timing.

`index_fraction` is the share of a turn the 1571 WD1770's index pulse (type I status bit
1, with the motor on) lasts, from the index, as `MfmDisk.index_fraction`; 0 keeps it from
ever showing. `INDEX_FRACTION` (0.02, `simdisk`'s and `simwd`'s) is the default.

Media are checked in Python (`check_media`) and natively, raising `ValueError`: `rpm` from
`RPM_MIN` (30) to `RPM_MAX` (3000), which keeps every revolution's cells and bytes (the
noise of a halftrack never given, a written track, an MFM track) small; a wander
amplitude below `rpm` in size, so the speed stays positive, and a period of at least
`WANDER_PERIOD_MIN` (1 us); and an `index_fraction` in [0, 1). A drive state whose disk
fails these, or whose WD1772 tracks are not the size its speed makes, does not load.

`MfmDisk(tracks, rpm=300.0, index_fraction=0.02, seed=0, write_protect=False)` holds a
1581's `{(cylinder, head): MfmTrack}`; `MfmTrack(data, flags=None)` is a track's bytes from
the index and per byte `MARK` (an `$A1`/`$C2` address mark) or `WEAK` (reads at random
from `seed`). A track never given (or written) reads weak, one turn long.
`tests/mfm.py` builds DOS-formatted tracks and whole 1581 disks (header, BAM, directory,
PRG files) for the tests, or a disk from a D81 image's bytes.

## Lines

Line numbers are `moses_core::iec` / `vagrant_moses.iec.LINES`: ATN 0, CLK 1, DATA 2,
SRQ 3, RESET 4. On the 1541 and 1571 VIA1 port B drives DATA (PB1) and CLK (PB3) through inverters and reads
DATA (PB0), CLK (PB2) and ATN (PB7); ATN drives CA1 inverted. The acknowledge gate holds
DATA while ATN and ATNA (PB4) differ. PB5-6 read the unit jumpers (`unit - 8`). On the 1571
VIA1 PA1 (FSDIR) set lets the 6526's CNT and SP drive SRQ and DATA; with it clear SRQ's
rising edges shift DATA into the 6526. VIA1 PA7 goes low on a byte boundary with SOE enabled
and returns high on access to either VIA2 data port.

Lines 8-23 are each drive slot's private copies of its CLK, DATA and SRQ and its halt
line (flipped at each standalone halt, and on a C64 at each [drive stop](#drive-stops) until
the run ends), 24-27 each slot's `ACK` line and 28-30 a standalone host's copies of the CLK, DATA
and SRQ it holds (`moses_core::iec`); nothing on the bus reads them.

On the 1581 the 8520's port B drives DATA (PB1) and CLK (PB3) and reads DATA (PB0), CLK
(PB2), ATN (PB7) and /WPRT (PB6); the acknowledge gate holds DATA while PB4 and ATN are
both set; ATN's assertion sets ICR FLAG. PB5 (FSDIR) set lets CNT and SP drive SRQ and DATA;
clear, SRQ's rising edges shift DATA in. Port A drives side select (PA0) and the motor
(PA2), reads /RDY (PA1), the unit (PA3-4) and /DISK CHNG (PA7), latched by an insert and
cleared by a step pulse with a disk in.

## Modelled

- The 6502 (jennings), RAM and ROM per the drive's decoding: the 1541's 2 KiB RAM
  (mirrored where `a & $1800` is 0 below `$8000`), VIAs at `a & $1C00` = `$1800`/`$1C00`
  below `$8000`, 16 KiB ROM mirrored from `$8000`; the 1571's 2 KiB RAM, VIAs at
  `$1800-$1FFF`, WD1770 every 4 bytes over `$2000-$3FFF`, 6526 every 16 bytes over
  `$4000-$7FFF`, 32 KiB ROM. The 6526's range is VICE's
  ([memiec.c](https://github.com/VICE-Team/svn-mirror/blob/main/vice/src/drive/iec/memiec.c))
  and the service manual's (PN-314002-04). `expansion` RAM at `$6000-$7FFF` takes its
  place there, so without one a write meant for that RAM reaches the 6526.
- Both 6522s: timers 1 and 2 (one-shot and free-run; T2 counting PB6 pulses holds, as
  nothing pulses PB6 in a drive), IFR/IER and the IRQ, ports with DDRs and pull-ups,
  CA1/CB1 latching, CA2/CB2 outputs. The shift register does not shift.
- The mechanism: spindle, stepper (`(new - old) & 3`, end stops at halftracks 0 and 84),
  motor, density, the read chain (SYNC after ten ones, BYTE READY to VIA2 CA1 and, with
  CA2 high, SO), the write chain, write protect (PB4), the 1571's side (VIA1 PA2) and
  track 0 sensor (PA0, low at halftracks up to `sensor_edge`, 5 by default).
- The 1571's 6526 (timers A and B, serial port with its start delay, ICR) and WD1770 as
  nybulah's `simwd71` has it: status, index (its width the disk's `index_fraction`),
  registers; type I commands end at once, type II and III find no
  MFM and stay busy until a Force Interrupt.
- The 1571 at 2 MHz: VIA1 PA5 set switches the CPU, through jennings' `Wire::clock`, from
  the cycle after the write; reset returns it to 1 MHz.
- The 1581: 8 KiB RAM, the 8520 at `$4000-$5FFF` (registers every 16 bytes), the WD1772
  every 4 bytes over `$6000-$7FFF`, 32 KiB ROM at `$8000`, open bus at `$2000-$3FFF`, the
  CPU at 2 MHz. The 8520 as the 1571's 6526 (TOD registers hold what is written and do not
  count). The WD1772 and its mechanism are a port of nybulah's `simwd` state machine with
  its constants: all type I-IV commands, the status bits' validity delays (`early` counts
  reads before them), spin-up and motor timeout, the index pulse (`index_fraction`), the
  DRQ window (`DRQ_WINDOW` 41) and slack, step rates and the stops (cylinders -1 and 83),
  weak bytes, CRCs, Read Track byte for byte, and `violations` (WD accesses by an
  instruction at an address that is a multiple of 4, nybulah's WDTEST rule).
- Lazily: nothing runs between accesses but the next IRQ or byte-ready event.
- `save/load` of the whole drive, canonical and deterministic: the same state and inputs
  give the same run.

## Not modelled

- Port B's jitter draws an offset per line read, where nybulah draws one per port read.
- The 8520's TOD counting, and MFM on the 1571's WD1770.
- The 1571's BYTE READY on VIA1 PA7, the 6522 shift registers, MFM under the WD1770, the
  bus RESET line.

## WD1772 constants

`vagrant_moses.wd1772` has the WD1772's constants by nybulah's `simwd` names, units and
values, read from the native core (`moses_core::drive::wd1772::NAMED`, `INDEX_FRACTION`,
`STEP_CYCLES`): `CPU_HZ`, `MFM_BPS`, `INDEX_FRACTION`, the status bits `BUSY`, `DRQ`, `LD`,
`CRCE`, `RNF`, `RT`, `WPROT`, `MO` and type I's `IP`, `T0`, `SU`; the delays in cycles
`STATUS_VALID`, `BUSY_VALID`, `SETTLE`, `FORCE_GAP`, `EARLY`, `DIR_SETUP`, `DRQ_WINDOW`,
and in byte times `WT_FIRST`, `WSEC_DRQ`, `WSEC_LD`, `WSEC_GAP`, `DAM_WINDOW`; `IP_LIMIT`,
`SPINUP_IP`, `MO_IDLE_IP` in index pulses; `STEP_CYCLES`; `OUTER_STOP`, `INNER_STOP`,
`CYLINDERS`; port A's `PA_SIDE`, `PA_RDY`, `PA_MOTOR`, `PA_CHNG`; `T0_OK`, `T0_NEVER`,
`T0_ALWAYS` (`wd={"tr00": ...}`); `MARK`, `WEAK`; and this model's `BUSY_MIN`, `RA_TAIL`.
`NAMED` holds them all.

`tests/test_drive_simwd.py` and `tests/test_drive_simdisk.py` are nybulah's `simwd` and
`simdisk` unit tests run on these drives: the WD1772 at register level on a halted 1581
(each access on its cycle through `poke`, `cpu_read` and `run`, with `busy_min = ra_tail =
0`), and the 1541/1571 mechanism, VIA2 and WD1770 through registers, runs and the trace.

## The 1581 DOS and nybulah's WD timing

With the default `drq_window=-1`, Read Sector keeps DRQ asserted until the CPU
reads the data register. A new byte replacing an unread byte sets Lost Data.
The DOS verifies buffered writes after format and can take longer than
`DRQ_WINDOW` to fetch a byte. A premature Lost Data error makes it retry until
the stack overwrites its buffer table. Other commands keep the `DRQ_WINDOW`
deadline. Set `drq_window=41` to apply it to all reads or 0 to disable the
extra deadline.

`WdConfig` (Python: `wd=`) has two settings beyond nybulah's, on by default because the
1581 DOS ROM needs them and 0 in nybulah's model: `busy_min` keeps BUSY set until
`STATUS_VALID` after a command write, since the DOS polls for BUSY set after each
command (`wdbusy`) and a command that ends at once would never show it; `ra_tail` keeps
BUSY a byte time past Read Address's last DRQ, since the DOS's loop tests BUSY before DRQ
and would leave the last CRC byte unread. With `busy_min` 0 the DOS waits for BUSY
forever; with `ra_tail` 0 it reads no ID and finds no file. nybulah drives its 1581 with its own code (`WDISSUE`), which
does not meet either case.

## Known differences from nybulah

`tools/nybulah_drive.py --nybulah PATH` runs the same drive code on nybulah's simulated
1541/1571/1581 (py65) and on this drive, from the same RAM, nybulah's seeded ROM fill and the
same tracks, and reports the first instruction, I/O access, bus state and RAM byte that
differ. nybulah runs with py65's `DEC abs` as 6 cycles and with V from a byte ready inside
an instruction set after it. With those, the programs (VIA timers, the IEC handshake, GCR
`BVC` read loops with SYNC waits, stepping and a write, the 1571's 6526 and WD1770,
nybulah's `track_1541` and `track_1571` capture code; on the 1581 with nybulah's
`DOS_CIA` state and `busy_min = ra_tail = 0`, the 8520's timers and ICR, the IEC
handshake through port B, fast serial out on SRQ and DATA, and every WD1772 command with
reads, writes, Read Track on formatted and never-written cylinders, the inner stop and
Force Interrupt) run the same instructions, accesses, bus levels and RAM but for these:

- Accesses happen on their bus cycle, where nybulah takes VIA1 at the instruction's start
  (and VIA2, the 6526 and the WD1770 three cycles in): every access is three cycles later
  in the native trace.
- A 6522 timer loads its counter the cycle after the write, and a read lands on its bus
  cycle: T1 reads one more than nybulah's, T2 (from a store before the code) two less.
- T1 in one-shot mode reloads its latch at underflow, as the 6522 does; nybulah's counter
  runs on past zero.
- V from an SO edge on an instruction's last cycle is set inside the next instruction's
  step (after the interrupt poll point), so the P recorded as that instruction starts
  lacks it; the tool leaves V out of P and relies on the branch paths and `PHP`.
- nybulah's VIA2 has no timers, IER or IRQ and its VIA1 no CA1 interrupt; here both VIAs
  are whole.
- Noise on halftracks never written comes from another generator; the tool gives every
  halftrack's cells to both.
- nybulah's 8520 timer A has no one-shot mode (CRA bit 3): it reloads and runs on, where
  the 8520 stops at the underflow; the tool's 1581 timer program runs continuous.
- nybulah's WD1772 drops BUSY too soon for the 1581 DOS (above): oracle limits, kept out
  of the comparison by `busy_min = ra_tail = 0`.
- nybulah's drive raises on an access to VIA2 at `$1C10` and its VIA2 keeps IER as a plain
  register; here VIA2 is mirrored (`$1C10` is `$1C00`) and IER reads back as the 6522's.

### Comparing instruction times

Arm the native machine with `history_arm(limit)` and
`drive_history_arm(unit, limit)`. Read each ring using
`execution_array(unit=None, take=True)`, passing the drive number for a drive.
The NumPy records use `vagrant_moses.machine.EXECUTION_DTYPE`. Each has the
local CPU cycle (`local`), the containing C64 cycle (`cycle`), PC, mapping,
three bytes starting at PC, A, X, Y, SP, P and interrupt entry code (`via`).
C64 codes 2, 3 and 4 mean IRQ, NMI and BRK. Drive mapping and via are zero.
The scheduler converts time at instruction start so rate changes preserve
alignment. Equal host cycles do not establish subcycle order. Reading drains
only the selected history unless `take=False`.
