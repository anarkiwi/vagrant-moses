# 1541 and 1571 drives

Native Commodore 1541 and 1571 drives in `moses_core::drive`, run on jennings' shared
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
```

- `attach_drive(unit=8, model="1541" | "1571", disk=None, rom=None)` puts the drive on the
  machine's `Bus` (`moses_core::bus`), the C64 leading and catching the drives up at least
  once a frame and at every serial bus access. The drive runs as from the machine's cycle 0,
  so its first run catches it up (DOS boots). Several units may be attached.
- With a drive attached, `run(limit)` stops at the first instruction start at or after
  `limit`, and `clone()` is refused. `digest()` and the machine's own state cover the C64
  only. Native backend only: the Python `Machine` raises `NotImplementedError`.
- CIA 2 port A drives ATN (PA3), CLK (PA4) and DATA (PA5) through inverters and reads
  CLK (PA6) and DATA (PA7). Without a drive the C64 reads its own lines back, as VICE does,
  on both backends. CIA 1's FLAG takes SRQ's falling edges, sampled at reads of its ICR
  and, while FLAG's interrupt is enabled, at each instruction start.

## Standalone

```python
from vagrant_moses.drive import Disk, Drive, Track

d = Drive("1541", unit=8, disk=Disk({(0, 36): cells}))  # rom=None: the DOS ROM
d.run(1_000_000)                  # drive cycles, to the next instruction boundary
d.set_lines(atn=True)             # True: the host pulls the line low
d.lines                           # {"atn": False, ...}: True while a line is high
d.host_lines, d.drive_lines       # what each side holds low
state = d.save(); d.load(state)
d.disk()                          # Disk: the tracks given and every track written
```

- `Drive(model="1541" | "1571", unit=8..11, disk=None, rom=None, expansion=(), trace=False)`.
  `rom=None` fetches the DOS ROM through `roms.drive_rom(model)` (VICE's
  `dos1541-325302-01+901229-05.bin` or `dos1571-310654-05.bin`, SHA-256 checked, cached,
  never in the repository). `expansion` adds RAM at `[lo, hi)` spans (`hi` 0 for
  `$10000`); a span in ROM space covers whole 4 KiB pages.
- `pc a x y sp p` read and set the CPU; `peek/poke` and `read(addr, n)/write(addr, data)`
  go through the drive's memory map (a write to a register has its side effects).
- `call(addr)` runs from `addr` with `$FFEF` pushed (`RETURN_TRAP` `$FFF0`); its `RTS`
  halts the CPU (`halted`); `run_until_halted(budget)` runs to that.
- `reset()` pulses RESET: the CPU from the reset vector, the VIAs, 6526 and WD1770 reset,
  the cycle count kept. The bus's RESET line is not sensed; the embedder calls it.
- `halftrack` reads and places the head.
- `trace=True` (or `set_trace(True)`) records, for `take_trace()`, numpy record arrays:
  `inst` (`cycle pc a x y sp p`, each instruction as it starts), `access` (`cycle addr
  value write dummy`, each access to a chip register or unmapped I/O) and `lines`
  (`cycle low`, the bus after each change, `low` one bit per line number).

The 2-core system behind it has a host core 0 that only advances time and holds the lines
`set_lines` asserts, and the drive as core 1.

## Rust

`Drive::new(model, rom, unit, disk)` (`Drive::with_expansion` adds RAM spans) implements
`bus::Peer`: `clocks()` (`[1 MHz]`; the 1571 `[1 MHz, 2 MHz]`), `connect(wires, index)`
and `core(index)`. `save/load`, `reset`, `peek/poke`, `call`, `disk()`, `cpu/cpu_mut`
work on it directly; `drive::standalone::Standalone` is the runner the Python class wraps.

## Tracks

`Disk(tracks, rpm=300.0, seed=0, write_protect=False)` holds `{(side, halftrack): Track}`;
`Track(cells, weak=None)` is one revolution of 0/1 cells from the index, `weak` the cells
that read at random (from `seed`). Track `n` is halftrack `2n`. A halftrack never given
reads as seeded noise, one revolution at its zone's density. A cell passes the head at
`floor(turns * n + 1e-6)`, `turns = rpm * t / 60e6`; the byte boundary after cell `k`
comes at `ceil((k / n) * 60e6 / rpm)`. Entering write mode resamples the track to the
density VIA2 PB5-6 selects (`round(60 * bit_rate(zone) / rpm)` cells, `bit_rate(zone) =
16e6 / (4 * (16 - zone))`). `Disk.from_image`/`to_image` and `MfmDisk.from_image`/`to_image`
convert disk images ([images.md](images.md)). `tests/gcr.py` builds GCR tracks and whole
1541 disks for the tests.

## Lines

Line numbers are `moses_core::iec` / `vagrant_moses.iec.LINES`: ATN 0, CLK 1, DATA 2,
SRQ 3, RESET 4. VIA1 port B drives DATA (PB1) and CLK (PB3) through inverters and reads
DATA (PB0), CLK (PB2) and ATN (PB7); ATN drives CA1 inverted. The acknowledge gate holds
DATA while ATN and ATNA (PB4) differ. PB5-6 read the unit jumpers (`unit - 8`). On the 1571
VIA1 PA1 (FSDIR) set lets the 6526's CNT and SP drive SRQ and DATA; with it clear SRQ's
rising edges shift DATA into the 6526.

## Modelled

- The 6502 (jennings), RAM and ROM per the drive's decoding: the 1541's 2 KiB RAM
  (mirrored where `a & $1800` is 0 below `$8000`), VIAs at `a & $1C00` = `$1800`/`$1C00`
  below `$8000`, 16 KiB ROM mirrored from `$8000`; the 1571's 2 KiB RAM, VIAs at
  `$1800-$1FFF`, WD1770 every 4 bytes over `$2000-$3FFF`, 6526 at `$4000-$400F`, open bus
  (the address's high byte) at `$6000-$7FFF`, 32 KiB ROM.
- Both 6522s: timers 1 and 2 (one-shot and free-run; T2 counting PB6 pulses holds, as
  nothing pulses PB6 in a drive), IFR/IER and the IRQ, ports with DDRs and pull-ups,
  CA1/CB1 latching, CA2/CB2 outputs. The shift register does not shift.
- The mechanism: spindle, stepper (`(new - old) & 3`, end stops at halftracks 0 and 84),
  motor, density, the read chain (SYNC after ten ones, BYTE READY to VIA2 CA1 and, with
  CA2 high, SO), the write chain, write protect (PB4), the 1571's side (VIA1 PA2) and
  track 0 sensor (PA0, low at halftrack 5 and below).
- The 1571's 6526 (timers A and B, serial port, ICR) and WD1770 as nybulah's `simwd71`
  has it: status, index, registers; type I commands end at once, type II and III find no
  MFM and stay busy until a Force Interrupt.
- Lazily: nothing runs between accesses but the next IRQ or byte-ready event.
- `save/load` of the whole drive, canonical and deterministic: the same state and inputs
  give the same run.

## Not modelled

- The 1571's 2 MHz mode (VIA1 PA5): the drive stays at 1 MHz. Its `clocks()` lists 2 MHz
  so a bus built for it needs no change when it comes.
- The 1571's BYTE READY on VIA1 PA7, the 6522 shift registers, MFM under the WD1770, the
  bus RESET line.

## Known differences from nybulah

`tools/nybulah_drive.py --nybulah PATH` runs the same drive code on nybulah's simulated
1541/1571 (py65) and on this drive, from the same RAM, nybulah's seeded ROM fill and the
same tracks, and reports the first instruction, I/O access, bus state and RAM byte that
differ. nybulah runs with py65's `DEC abs` as 6 cycles and with V from a byte ready inside
an instruction set after it. With those, the programs (VIA timers, the IEC handshake, GCR
`BVC` read loops with SYNC waits, stepping and a write, the 1571's 6526 and WD1770,
nybulah's `track_1541` and `track_1571` capture code) run the same instructions, accesses,
bus levels and RAM but for these:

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
