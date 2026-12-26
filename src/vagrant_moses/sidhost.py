"""Cycle-exact SID driver hosting for decoded PSID and RSID images."""

from __future__ import annotations

import operator
from itertools import chain
from typing import Callable, List, NamedTuple, Optional, Tuple, Union

from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU

from . import machine as vagrant_machine, memmap as mm
from .c64 import psid_iomap
from .machine import Machine, NativeSid
from .roms import KERNAL_VECTORS, poweron_writes
from .sid import PyNativeSid

#: The BASIC ``LOAD`` pointers ``SidTuneBase::placeSidTuneInC64mem`` sets: the load
#: end in the variables / arrays / strings start pointers and the KERNAL load end,
#: the load start in the KERNAL load start.
BASIC_END_POINTERS = (mm.VARTAB, mm.ARYTAB, mm.STREND, mm.EAL)
BASIC_START_POINTER = mm.SAL

#: ``psiddrv::install`` clears ``$0000-$03FE`` (``0x3FF`` bytes) before a PSID runs.
PSID_DRIVER_CLEARED = 0x3FF

#: ``$D011`` and ``$D012`` as the KERNAL's ``CINT`` writes them (its table at ``$ECB9``): the
#: display on, YSCROLL 3, the compare on line 311.
KERNAL_VIC = ((mm.VIC_CONTROL_1, 0x9B), (mm.VIC_RASTER, 0x37))


def place_tune(ram, load: int, image) -> None:
    """Load ``image`` at ``load`` into ``ram`` as libsidplayfp places a tune.

    The zero-page pointers a BASIC ``LOAD`` leaves (:data:`BASIC_END_POINTERS`,
    :data:`BASIC_START_POINTER`) are set first, so a tune reading them sees its own
    bounds, then the image, which wins where it covers them.
    """
    load &= 0xFFFF
    end = (load + len(image)) & 0xFFFF
    for addr in BASIC_END_POINTERS:
        ram[addr : addr + 2] = end.to_bytes(2, "little")
    ram[BASIC_START_POINTER : BASIC_START_POINTER + 2] = load.to_bytes(2, "little")
    ram[load : load + len(image)] = image


_IRQ_I = 0x04

_DRIVER = """
playnum: .byte 0
speed: .byte 0
initvec: .word 0
playvec: .word 0
initiomap: .byte 0
playiomap: .byte 0
video: .byte 0
clock: .byte 0
flags: .byte 0
play: JMP (playvec)
init: JMP (initvec)
cold: SEI
  LDA #$00
  STA $D01A
  LDA $D019
  STA $D019
  LDA #$7F
  STA $DC0D
  STA $DD0D
  LDA $DC0D
  LDA $DD0D
  LDA #$0F
  STA $D418
  LDA video
  BEQ ntsc
  LDX #$25
  LDY #$40
  JMP timer
ntsc: LDX #$95
  LDY #$42
timer: STX $DC04
  STY $DC05
  LDX #$9B
  LDY #$37
  EOR clock
  ORA initiomap
  BEQ vicinit
  LDX #$1B
  LDY #$00
vicinit: STX $D011
  STY $D012
  LDA initiomap
  BEQ irqinit
  LDA playiomap
  BEQ irqinit
  LDX #<irqjob
  STX $0314
irqinit: LDA speed
  BNE ciainit
  LDA #$81
  STA $D01A
  JMP setiomap
ciainit: LDA #$81
  LDX #$01
  STA $DC0D
  STX $DC0E
setiomap: LDA initiomap
  BNE setbank
  LDA #$37
setbank: STA $01
  LDA flags
  PHA
  LDA playnum
  PLP
  JSR init
  LDA initiomap
  BEQ idle
  LDA playiomap
  BEQ run
  LDA #$37
  STA $01
run: CLI
idle: JMP idle
irqjob: LDA $01
  PHA
  LDA playiomap
  STA $01
  LDA #$00
  JSR play
  PLA
  STA $01
  DEC $D019
irqret: LDA $DC0D
  PLA
  TAY
  PLA
  TAX
  PLA
  RTI
exception: .byte $02
"""


_CYCLE = operator.itemgetter(0)


class _Anywhere:
    """A watch set holding every address: the trap re-derives the real one."""

    def __contains__(self, addr: int) -> bool:
        return True


_STALE = _Anywhere()


class _PyTrapMachine(Machine):
    """The pure-Python :class:`~vagrant_moses.machine.Machine` with a trap: a fetch at
    a watched address goes to ``trap(machine)`` before decoding it.

    The native machine does this itself (``set_trap``/``arm_at``/``on_port_write``);
    this is the same contract for the Python backend.

    ``trap`` returns True once it has run the call (it has set ``mpu.pc``), and the
    fetch is made again at the new ``pc``. Nothing is watched until the CPU reaches
    ``idle`` (the tune's init has returned) or the first interrupt is taken; after
    that the watch is stale at each write to the CPU port, and ``trap`` rebuilds it
    for the new banking.
    """

    def __init__(
        self,
        *args,
        trap: Callable[[Machine], bool],
        interrupted: Callable[[], bool],
        **kwargs,
    ):
        super().__init__(*args, **kwargs, backend="python")
        self.trap, self.interrupted, self.idle = trap, interrupted, None
        self.armed = False
        self.watch = frozenset()

    def __setitem__(self, addr: int, value: int) -> None:
        super().__setitem__(addr, value)
        if addr <= 1 and self.armed:
            self.watch = _STALE

    def _decode(self) -> None:
        if not self.armed and (self.mpu.pc == self.idle or self.interrupted()):
            self.armed, self.watch = True, _STALE
        while self.mpu.pc in self.watch and self.trap(self):
            pass
        super()._decode()


def _stale(machine) -> None:
    """A CPU port write: the trap's watch set is for the old banking."""
    machine.watch = machine.WATCH_ALL


def iomap(header, addr: int) -> int:
    """psiddrv's ``$01`` bank value for code at ``addr`` (0: real C64 environment)."""
    if not header.is_psid or addr == 0:
        return 0
    return psid_iomap(addr)


def driver_base(header, size: int) -> int:
    """The page psiddrv relocates itself to.

    The header's free page (PSID v2+), else the first page outside the tune and
    BASIC ROM.
    """
    load = header.real_load_address
    if load + size > 65536:
        raise ValueError("SID payload overruns memory")
    first, last = load >> 8, (load + size - 1) >> 8
    page = header.start_page if header.version >= 2 else 0
    if page in (0, 0xFF):
        page = next(
            (
                p
                for p in range(4, 0xD0)
                if not first <= p <= last and not 0xA0 <= p <= 0xBF
            ),
            None,
        )
        if page is None:
            raise ValueError("no free page for SID driver")
    return page << 8


def driver(header, size):
    """Assemble the driver for a header and its payload byte count."""
    base = driver_base(header, size)
    code, labels = Assembler(MPU()).assemble_program(_DRIVER, base)
    return bytes(code), labels, base


def boot(
    machine: Machine,
    header,
    image,
    subtune: int = 0,
    tune_ntsc: Optional[bool] = None,
    poweron=None,
    vic=KERNAL_VIC,
) -> Tuple[int, int]:
    """Install sidplayfp's PSID driver and the tune; reset into the driver.

    ``poweron`` is the ``(address, bytes)`` RAM image an RSID starts from
    (:func:`~vagrant_moses.roms.poweron_writes`), ``vic`` the ``(address, value)`` VIC-II
    registers it finds held since power-on, so its first frame has the badlines of every
    other; ``()`` is libsidplayfp's chip, blank until the driver runs. Returns the reset
    cycle and the driver's idle loop, which the CPU reaches once the tune's init has
    returned.
    """
    load = header.real_load_address
    rsid = not header.is_psid
    code, labels, base = driver(header, len(image))
    ram = machine.ram
    ram[:PSID_DRIVER_CLEARED] = bytes(PSID_DRIVER_CLEARED)
    if rsid:
        for addr, data in poweron or KERNAL_VECTORS:
            ram[addr : addr + len(data)] = data
        for addr, value in vic:
            machine.io_write(addr, value)
    video = 0 if machine.ntsc else 1
    ram[mm.PALNTS] = video
    exception = labels["exception"]
    vectors = (labels["irqret"], exception, exception)
    for i, vector in enumerate(vectors[: 1 if rsid else 3]):
        ram[0x314 + 2 * i : 0x316 + 2 * i] = vector.to_bytes(2, "little")
    ram[0x328:0x32A] = labels["setiomap"].to_bytes(2, "little")
    init = header.init_address or load
    speed = 1 if rsid or header.cia_speed(subtune) else 0
    clock = video if tune_ntsc is None else int(not tune_ntsc)
    ram[base : base + len(code)] = code
    ram[base : base + 11] = bytes(
        (subtune & 0xFF, speed)
        + tuple(init.to_bytes(2, "little"))
        + tuple(header.play_address.to_bytes(2, "little"))
        + (iomap(header, init), iomap(header, header.play_address))
        + (video, clock, 0 if rsid else _IRQ_I)
    )
    place_tune(ram, load, image)
    return machine.reset(labels["cold"]), labels["idle"]


def resolve_ntsc(header, clock: Optional[str] = None) -> Tuple[bool, Optional[bool]]:
    """``(machine_ntsc, tune_ntsc)``: the header clock picks the machine."""
    tune = {1: False, 2: True}.get((header.flags >> 2) & 3)
    if clock is not None:
        key = clock.strip().upper()
        if key not in ("PAL", "NTSC"):
            raise ValueError(f"clock must be 'PAL' or 'NTSC', got {clock!r}")
        return key == "NTSC", tune
    return bool(tune), tune


class SidtraceRow(NamedTuple):
    """One sidtrace CSV row: a changed SID register write or an interrupt event.

    A write has int ``chip``, ``reg`` and ``value``; an interrupt row has ``chip``
    and ``reg`` ``None`` and ``value`` a raise, a ``*_entry`` or ``"rti"``. Delta fields are ``None`` until their source fires.
    """

    cycle: int
    since_nmi: Optional[int]
    since_video_irq: Optional[int]
    since_cia_irq: Optional[int]
    chip: Optional[int]
    reg: Optional[int]
    value: Union[int, str]


def timed_rows(raw):
    """Logged ``(cycle, chip, reg, value)`` tuples as sidtrace :class:`SidtraceRow`."""
    last: dict[str, int] = {}
    for cycle, chip, register, value in raw:
        if chip is None and value in SOURCES:
            last[value] = cycle
        since = [cycle - last[s] if s in last else None for s in SOURCES]
        yield SidtraceRow(cycle, *since, chip, register, value)


SOURCES = ("nmi", "video_irq", "cia_irq")


ENTRY_SOURCES = {f"{s}_entry": s for s in SOURCES}


def nested(rows) -> bool:
    """Whether the trace logs RTIs (sidtrace >= v0.6.0), so handler nesting is known."""
    return any(r.value == "rti" and r.chip is None for r in rows)


def handler_sources(rows) -> List[Optional[str]]:
    """The interrupt source whose handler executes each row, ``None`` otherwise.

    Each ``*_entry`` pushes its source (``brk_entry`` the running one) and each
    ``rti`` pops, so a write belongs to the innermost running handler. A trace
    with no ``rti`` rows (a handler that never returned, sidtrace < v0.6.0, or a
    main loop that set the I flag) cannot be nested, so every row is ``None``.
    """
    if not nested(rows):
        return [None] * len(rows)
    stack: List[Optional[str]] = [None]
    out: List[Optional[str]] = []
    for row in rows:
        if row.chip is None:
            if row.value == "rti":
                if len(stack) > 1:
                    stack.pop()
            elif row.value == "brk_entry":
                stack.append(stack[-1])
            elif row.value in ENTRY_SOURCES:
                stack.append(ENTRY_SOURCES[row.value])
        out.append(stack[-1])
    return out


class InterruptHost:
    """Run a decoded SID payload under the interrupt driver.

    Pass a pypsid header and the payload without its load prefix. Chip order
    follows the header. A trap can intercept fetches after init or IRQ entry.
    ``machine`` is the live Machine. ``start`` is its cycle at driver reset. ``poweron``
    and ``vic`` are what an RSID starts from, as :func:`boot` takes them.
    """

    def __init__(
        self,
        header,
        image,
        subtune: int = 0,
        *,
        clock: Optional[str] = None,
        cia_new: bool = False,
        poweron=None,
        vic=KERNAL_VIC,
        trap: Optional[Callable[[Machine], bool]] = None,
        backend: Optional[str] = None,
    ):
        if header.is_rsid and header.flags & 0x02:
            raise ValueError("RSID BASIC tunes need the BASIC interpreter")
        ntsc, tune_ntsc = resolve_ntsc(header, clock)
        extra = header.sid_addresses[1:]
        model = "8580" if header.sid_model_codes[0] == 2 else "6581"
        models = [model] + [
            {1: "6581", 2: "8580"}.get(code, model)
            for code in header.sid_model_codes[1:]
        ]
        self._raw: List[tuple] = []
        self._events: List[Tuple[int, None, None, str]] = []
        native = backend != "python" and vagrant_machine.NATIVE
        factory = NativeSid if native else PyNativeSid
        self.models = tuple(models)
        self.chips = tuple(factory(m) for m in self.models)
        sids = {mm.SID_BASE: self.chips[0]}
        sids.update({a & 0xFFE0: self.chips[i] for i, a in enumerate(extra, 1)})
        self.interrupted = False
        event = None if trap is None else self._trapped_event
        if trap is None or native:
            self.machine = Machine(ntsc, sids, cia_new, event, backend=backend)
        else:
            self.machine = _PyTrapMachine(
                ntsc,
                sids,
                cia_new,
                event,
                trap=trap,
                interrupted=lambda: self.interrupted,
            )
        if poweron is None and header.is_rsid:
            poweron = poweron_writes() or KERNAL_VECTORS
        self.start, idle = boot(
            self.machine, header, image, subtune, tune_ntsc, poweron, vic
        )
        if trap is not None and native:
            self.machine.set_trap(trap, self.machine.WATCH_ALL)
            self.machine.arm_at(idle)
            self.machine.on_port_write(_stale)
            self.machine.set_decode_hook(self._arm_on_interrupt)
        elif trap is not None:
            self.machine.idle = idle
        video = mm.video(ntsc)
        self.clock_hz, self.frame_cycles = video.clock_hz, video.cycles_per_frame

    def _trapped_event(self, cycle: int, name: str) -> None:
        self._events.append((cycle, None, None, name))
        self.interrupted |= name.endswith("_entry")

    def _arm_on_interrupt(self, machine) -> None:
        """Native decode hook: arm at the first fetch after an interrupt is taken."""
        if self.interrupted or machine.armed:
            if not machine.armed:
                machine.arm_at(machine.mpu.pc)
            machine.set_decode_hook(None)

    def _drain_events(self) -> List[Tuple[int, None, None, str]]:
        """The events since the last drain: the machine's own log, read once it has run
        (a sink takes the interpreter's lock at each event), or with a trap the sink's.
        """
        events, self._events = self._events, []
        if self.machine.events:
            events = [(cycle, None, None, name) for cycle, name in self.machine.events]
            self.machine.clear_events()
        return events

    def _sync(self) -> None:
        """Append what the chips and the machine's events logged since the last sync to ``_raw``.

        Each stream is in order and the streams are concatenated chips first, so the
        stable sort by cycle breaks ties the way execution did: a raise at the cycle of a
        write follows it, the write being the last cycle of its instruction.
        """
        new = []
        for chip, dev in enumerate(self.chips):
            new.append([(c, chip, r, v) for c, r, v in dev.drain_rows()])
        new = [stream for stream in new + [self._drain_events()] if stream]
        if len(new) > 1:
            new = [sorted(chain.from_iterable(new), key=_CYCLE)]
        if new:
            self._raw.extend(new[0])

    @property
    def raw(self) -> List[tuple]:
        """Undrained ``(cycle, chip, reg, value)`` rows in execution order.

        Events are ``(cycle, None, None, name)``.
        """
        self._sync()
        return self._raw

    def drain_raw(self) -> List[tuple]:
        """Take all undrained register changes and events, keeping all-write logs intact."""
        rows, self._raw = self.raw, []
        return rows

    @property
    def cycle(self) -> int:
        """The machine's current cycle (sidplayfp's clock)."""
        return self.machine.t

    @property
    def jammed(self) -> bool:
        """The CPU hit a JAM opcode; sidplayfp stops there."""
        return self.machine.jammed

    def run(self, cycles: int) -> None:
        """Run ``cycles`` more cycles."""
        self.machine.run(self.machine.t + cycles)

    def rows(self) -> List[SidtraceRow]:
        """Undrained rows, with deltas since the first undrained raise."""
        return list(timed_rows(self.raw))
