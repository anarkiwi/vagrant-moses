# VICE binary monitor

Serve a native machine with [VICE binary monitor API v2](https://vice-emu.sourceforge.io/vice_13.html).
The following example runs a counter at `$1000` and stores its value at `$2000`.

```python
from vagrant_moses.binmon import serve
from vagrant_moses.machine import Machine

m = Machine(backend="native")
m.ram[0x1000:0x1007] = bytes.fromhex("e8 8e 00 20 4c 00 10")
m.reset(0x1000)
serve(m, history=4096)
```

Connect from a second Python process with `vice-driver` installed.

```python
from vice_driver.binmon import BinMon, CHECK_STORE

with BinMon(auto_resume=False) as client:
    point = client.checkpoint_set(0x2000, op=CHECK_STORE, stop_when_hit=True)
    client.wait_for_checkpoint(point.checknum)
    print(client.mem_get(0x2000, 0x2000), client.cpuhistory_get(2))
    client.quit()
```

## Screen snapshots

Use `vagrant_moses.binmon.screen(machine)` for a local native machine.
Use `vice_driver.screen.parse_screen_response(client.screen_get())` for the current VIC bank, screen codes, colour RAM, character glyphs and bitmap address. SCREEN_GET reads the current registers and memory without executing the CPU. It does not capture mid-frame changes.

## Session

`serve(machine, host="127.0.0.1", port=6502, *, history=65535, ready=None)`
blocks until QUIT and returns `True`. With `port=0`, the OS chooses a free port.
The optional `ready` callback receives the bound `(host, port)` once the socket
is listening, before the first accept.
The protocol grants full machine control without authentication. Bind only to trusted
interfaces. For an existing connected socket use `serve_client(machine, connection,
history=...)`. The caller owns that socket. The return value is true for QUIT and
false for disconnect.

One client controls the machine at a time. It starts halted at an instruction
boundary. EXIT resumes execution until another request, a stopping checkpoint or a
jam. ADVANCE_INSTRUCTIONS steps the C64, optionally stepping over JSR.
EXECUTE_UNTIL_RETURN follows nested calls to the matching RTS or RTI.
The server reports checkpoint hits, register state and STOPPED, RESUMED or JAM
events. Disconnect drops session checkpoints and history and leaves the machine
halted for the next client. On QUIT or disconnect, each CPU returns to its
previous history limit with an empty ring. CPUs that started disarmed stay disarmed.

## Commands and limits

- Attach drives with `Machine.attach_drive` before serving. Memspace 0 addresses
  the C64, and 1 through 4 address drives 8 through 11. A drive checkpoint stops
  the whole bus. Read the drive's PC and registers using its memspace.
- Use BANKS_AVAILABLE and REGISTERS_AVAILABLE to discover IDs. MEM_GET and MEM_SET
  use inclusive ranges. The C64 banks are default/CPU, RAM, ROM and I/O. Drives
  use bank 0. Reads with side effects disabled preserve interrupt flags. A
  host SID without a peek operation returns `$FF` in this mode. Writes go to
  the selected mapping, including device registers.
- Checkpoints support execute, load and store ranges, toggling, counting, silent
  counts, temporary removal and stopping. CONDITION_SET accepts one comparison
  of PC, A, X, Y, SP, P or a memory byte with a hexadecimal constant.
  `@($0400)` is a byte of the checkpoint's own memspace. VICE's `@cpu:($0400)`
  or `@io:$d012` is a byte of the C64's, in the bank named as BANKS_AVAILABLE
  names it, also for a drive's checkpoint.
  Operators are `==`, `!=`, `<`, `<=`, `>` and `>=`. An empty condition clears it.
  Watchpoint conditions see registers and memory at the next instruction boundary.
- CPUHISTORY_GET returns the most recent instructions in execution order. Each
  CPU records up to `history` entries independently. Zero disables recording.
- KEYBOARD_FEED uses the KERNAL buffer and scheduled keys for overflow. RESET
  uses the C64 reset vector and current machine clock. Mode 1 also resets
  attached drives. Modes 8 through 11 reset just the named drive.
- INFO reports the package version. PING leaves the machine halted.
  DISPLAY_GET returns a failure because the VIC model has no framebuffer.
  DUMP and UNDUMP return failures because the VSF importer requires separate
  RAM and CPU state and there is no complete VSF round trip.

## In-process PAL monitor

Install the `monitor` extra and use the native machine. `EmuMon` is a
`vice_driver.monitor.Monitor`, so `vice_driver`'s waits (`wait_for_state`,
`wait_for_store`, `verify`) drive it as they drive a `BinMon`. Its checkpoints are
the binary monitor's above: execute, load and store ranges on the C64 or a drive,
conditions, temporary and silent ones. It inherits `vice_driver.monitor.MonitorMixin`,
so `stop_checkpoint`, `enabled`, `run_until_pc`, `registers` and `set_registers` by
name, `tap`, `type_text` and `pressed` are `BinMon`'s own. It also has instruction
steps, key matrix taps, registers by id and memory banks. A disk is readable as soon
as it is attached, so `wait_for_disk` and `attach_drive(..., wait=True)` run nothing. The monitor owns the
machine's decode trap. A clone carries its own checkpoints and counters, pending
boundary test and key release, and `adopt` moves them to the machine taken. The
marker should be an instruction executed once per frame by the program under test.

It differs from a `BinMon` on a VICE in these ways:

- A wait's `timeout` is emulated time, spent to the cycle. A wait that spends it
  raises `BinmonTimeout` (`run_until` returns false) and leaves the machine on that
  cycle, which may be inside an instruction.
- A step that ends on a checkpointed pc counts it when the CPU resumes, as VICE does.
  A load or store by the stepped instruction counts at once.
- `advance_instructions` has no step over subroutines.

```python
from vagrant_moses.driver import Driver, FrameClock, Prog
from vagrant_moses.monitor import EmuMon

clock = FrameClock(frame_pc)
monitor = EmuMon(machine, marker=frame_pc)
driver = Driver(clock)
program = Prog(budget=985248, marker=frame_pc).step().run(frame_pc, 0.5)
outcomes, monitors = driver.forks(monitor, [program])
```

`Driver.execute` mutates its monitor. `Driver.forks` leaves the base machine
unchanged. A timed wait that exceeds its budget in native execution replays
from the initial state through the monitor to preserve the timeout boundary.
`Driver.interpret` also accepts a remote BinMon. Its waits take host time, so
the driver counts marker arrivals to bound the wait in emulated time, and calls
registered `driver.watch[(operation, address)]` callbacks while stopped. The
driver's stops are the monitor's `stop_checkpoint`s, and `FrameClock` counts
frames on the monitor's one plain execute checkpoint at the marker.

### Clock

A driver that takes its time from `vice_driver.clock.clock_of(monitor)` gets
`monitor.clock`, a `MachineClock(monitor, rate=1)`: `monotonic()` is the machine's cycle in
seconds of its own PAL or NTSC clock, and `sleep(s)` runs the machine for at least `s`
seconds, on to the next instruction boundary, so results depend only on the inputs. With
`rate=5` the machine runs five seconds for each the driver waits, and a checkpoint wait's
timeout allows five PAL seconds for each of its own, so limits meant for a warped emulator
hold. Assign `monitor.clock` to use another clock; those timeouts are then in emulated PAL
seconds.

```python
from vagrant_moses.monitor import EmuMon, MachineClock

def drain(machine):
    record(machine.history_array())

monitor = EmuMon(machine)
monitor.clock = MachineClock(monitor, rate=5)
monitor.on_run = drain
monitor.clock.sleep(0.5)
twin = monitor.clone()
```

`monitor.run_cycles(count)` is a sleep counted in cycles. Both follow the rules of waits:

- A checkpoint test owed by a step is done first, and the last boundary's test is done
  before returning, so silent checkpoints count every arrival once.
- A stop checkpoint ends the sleep before its instruction executes and raises
  `BinmonError`, as it ends a wait for something else. The next sleep or wait goes on
  from there. Disable stop checkpoints that a sleep should pass.
- A held tap is released on the cycle it expires.
- A CPU jam raises `BinmonError`.

`monitor.on_run`, when set, is called with the machine after every run the monitor makes,
in sleeps, waits and steps, including one that ends in an exception. Runs are then cut to
what the armed C64 history and access rings can hold (`history_limit`, `access_limit`),
so a callback that drains them misses nothing. Drive histories are not counted. Waits
keep their exact budget and may cut an instruction: its accesses can then arrive in two
batches with overlapping cycles. Driver programs are interpreted while `on_run` is set.

A clone has its own `MachineClock` at the same rate; another assigned clock is shared as it
is. It shares `on_run`, which receives the clone's machine, unless the callback has a
`clone()` method, whose result it then gets. `clone` and `adopt` arm the C64 history and
access rings on the machine they take, at the limits the monitor's last one had, unless it
is armed already.

### Waits and keys

```python
with monitor.held("LSHIFT", "F1"):     # names of vice_driver.keys, or (row, col)
    monitor.run_cycles(3 * 19656)
monitor.wait_until(lambda: machine.ram[0x02], timeout=5, what="the title")
monitor.wait_drive_idle(8)
```

`wait_until(ready, timeout, what)` tests `ready()` at once and after each frame, and raises
`TimeoutError` naming `what` after `timeout` emulated seconds. `wait_drive_idle(unit=8,
timeout=60)` waits so for a drive's motor to stop (`drive.motor_on(machine, unit)`), which
its DOS does some time after the last access.

### Recording a run

`monitor.record(writers=False)` sets `on_run` to a `vagrant_moses.runlog.RunLog` of the
instructions the C64 runs from RAM from here on, and returns it:

- `executed`: bool [65536], the addresses of the instructions. `take(lo=0, hi=0x10000)`
  returns those in `[lo, hi)` ascending and clears all of it.
- `instructions`: the distinct instructions, a `pc` and three `bytes` each (zero past the
  instruction's length), by pc. `patched(image)` gives those that a 64 KiB `image` does not
  hold: the operands self-modifying code ran with. `dispatched(image, lo=0, hi=0x10000)`
  gives the targets of the `JSR` and absolute `JMP` among them, `{pc: {target}}`.
- `writer`, with `writers=True`: int64 [65536], the pc of the instruction that last stored to
  each byte of RAM, -1 for none. An interrupt's pushes count as the interrupted
  instruction's. Host and DMA writes are not seen.

```python
log = monitor.record(writers=True)
monitor.run_cycles(985248)
targets = log.dispatched(image, 0x0801, 0x2000)
twin = monitor.clone()                 # twin.on_run goes on from log, apart from it
```

A `RunLog` may also be called with a machine whose rings the caller arms. It raises
`RuntimeError` when a ring it reads is not armed or the access ring dropped rows; a history
ring that wrapped between calls cannot be told, so size it for the run.

## Tracker automation

Both monitor front ends implement KEYMATRIX_SET, KEYMATRIX_TAP,
KEYMATRIX_GET, SCREEN_GET and CPUHISTORY_GET. A tap holds one to sixteen
matrix keys. In observed mode the first matching CIA1 read releases the
chord. The scan mask follows asid-vice's CIA1 hooks. Fixed mode holds for
the requested video frames. Both modes report total and matching reads.
Use explicit mode 1 for fixed holds. RESTORE is available through
KEYMATRIX_SET. The direct monitor advances only on steps, waits and its clock's sleeps.
Use the binary monitor with BinMon auto-resume for applications that rely
on execution between commands. Set `EmuMon(machine, history=0)` to leave
instruction recording under caller control.

`EmuMon.attach_drive(path, unit=8)` and a trusted
`serve_client(machine, connection, local_files=True)` accept D64, D71,
D81, G64 and G71 images with the images extra. Use a working copy.
An absent drive needs its DOS ROM. Changing disks preserves the drive CPU
and RAM. Use a compatible drive type for each image. Flush after the guest
closes files. Detach, reattach and monitor close also flush changed media
and reject concurrent file changes. A sector image cannot preserve
arbitrary track layouts. TCP `serve` disables host filesystem commands.
