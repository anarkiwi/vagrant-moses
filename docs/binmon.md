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
  of PC, A, X, Y, SP, P or a byte such as `@($0400)` with a hexadecimal constant.
  Operators are `==`, `!=`, `<`, `<=`, `>` and `>=`. An empty condition clears it.
  Watchpoint conditions see registers at the next instruction boundary.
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

Install the `monitor` extra and use the native machine. The monitor owns its
decode trap. It supports execute checkpoints, instruction steps, keyboard taps,
registers, and memory banks. A clone carries its own checkpoint counters, pending
boundary test and key release. The marker should be an instruction executed once
per frame by the program under test.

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
`Driver.interpret` also accepts a remote BinMon implementing
`wait_for_checkpoints`. It counts marker arrivals to bound the wait and calls
registered `driver.watch[(operation, address)]` callbacks while stopped.

### Clock

A driver that takes its time from `vice_driver.clock.clock_of(monitor)` gets
`monitor.clock`, a `MachineClock(monitor, rate=1)`: `monotonic()` is the machine's cycle in
seconds of its own PAL or NTSC clock, and `sleep(s)` runs the machine for at least `s`
seconds, on to the next instruction boundary, so results depend only on the inputs. With
`rate=5` the machine runs five seconds for each the driver waits. Wait timeouts stay in
emulated PAL seconds. Assign `monitor.clock` to use another clock.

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

A clone has its own `MachineClock` at the same rate and shares `on_run`, which receives
the clone's machine. Another assigned clock is shared as it is.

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
