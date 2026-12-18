"""The 1581's WD1772 constants by nybulah's ``simwd`` names, read from the native core.

Times are in 2 MHz CPU cycles (:data:`CPU_HZ`) but where named in index pulses (``*_IP``,
``IP_LIMIT``) or byte times (``WSEC_*``, ``WT_FIRST``, ``DAM_WINDOW``), as ``simwd`` has them.
"""

from __future__ import annotations

from typing import Dict, Tuple

from . import _core

#: Every constant by name, as the native core exports it.
NAMED: Dict[str, object] = dict(_core.WD1772)

CPU_HZ: int = NAMED["CPU_HZ"]
MFM_BPS: int = NAMED["MFM_BPS"]
NEVER: int = NAMED["NEVER"]
INDEX_FRACTION: float = NAMED["INDEX_FRACTION"]
#: :class:`vagrant_moses.drive.MfmTrack` flag bits.
MARK: int = NAMED["MARK"]
WEAK: int = NAMED["WEAK"]

#: Status bits; type I commands show IP, T0 and SU in place of DRQ, LD and RT.
BUSY: int = NAMED["BUSY"]
DRQ: int = NAMED["DRQ"]
LD: int = NAMED["LD"]
CRCE: int = NAMED["CRCE"]
RNF: int = NAMED["RNF"]
RT: int = NAMED["RT"]
WPROT: int = NAMED["WPROT"]
MO: int = NAMED["MO"]
IP: int = NAMED["IP"]
T0: int = NAMED["T0"]
SU: int = NAMED["SU"]

#: Command flag bits.
H_FLAG: int = NAMED["H_FLAG"]
V_FLAG: int = NAMED["V_FLAG"]
E_FLAG: int = NAMED["E_FLAG"]
U_FLAG: int = NAMED["U_FLAG"]
M_FLAG: int = NAMED["M_FLAG"]

#: The track 0 sensor's modes (``wd={"tr00": ...}``).
T0_OK: int = NAMED["T0_OK"]
T0_NEVER: int = NAMED["T0_NEVER"]
T0_ALWAYS: int = NAMED["T0_ALWAYS"]

#: Delays and windows.
SETTLE: int = NAMED["SETTLE"]
IP_LIMIT: int = NAMED["IP_LIMIT"]
SPINUP_IP: int = NAMED["SPINUP_IP"]
MO_IDLE_IP: int = NAMED["MO_IDLE_IP"]
DAM_WINDOW: int = NAMED["DAM_WINDOW"]
WSEC_DRQ: int = NAMED["WSEC_DRQ"]
WSEC_GAP: int = NAMED["WSEC_GAP"]
DRQ_WINDOW: int = NAMED["DRQ_WINDOW"]
WSEC_LD: int = NAMED["WSEC_LD"]
WT_FIRST: int = NAMED["WT_FIRST"]
BUSY_VALID: int = NAMED["BUSY_VALID"]
STATUS_VALID: int = NAMED["STATUS_VALID"]
EARLY: int = NAMED["EARLY"]
FORCE_GAP: int = NAMED["FORCE_GAP"]
DIR_SETUP: int = NAMED["DIR_SETUP"]
#: Cycles between step pulses, by chip (WD1772, WD1770) and the command's rate bits.
STEP_CYCLES: Tuple[Tuple[int, ...], ...] = tuple(map(tuple, NAMED["STEP_CYCLES"]))
#: The 1581's settings beyond nybulah's (``wd={"busy_min": ..., "ra_tail": ...}``).
BUSY_MIN: int = NAMED["BUSY_MIN"]
RA_TAIL: int = NAMED["RA_TAIL"]

#: CIA port A bits: side select and motor out, /RDY and /DISK CHNG in.
PA_SIDE: int = NAMED["PA_SIDE"]
PA_RDY: int = NAMED["PA_RDY"]
PA_MOTOR: int = NAMED["PA_MOTOR"]
PA_CHNG: int = NAMED["PA_CHNG"]
#: The carriage's stops (cylinders) and the cylinders a disk holds.
OUTER_STOP: int = NAMED["OUTER_STOP"]
INNER_STOP: int = NAMED["INNER_STOP"]
CYLINDERS: int = NAMED["CYLINDERS"]
