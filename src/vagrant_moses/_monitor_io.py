"""Keyboard injection and host disk bindings for stopped native machines."""

from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from tempfile import NamedTemporaryFile

from vice_driver.protocol import (
    RELEASE_MANUAL,
    RELEASE_NONE,
    RELEASE_OBSERVED,
    RELEASE_TIMEOUT,
    TAP_MODE_FIXED,
    TAP_MODE_OBSERVED,
    BinmonError,
    TapResult,
)
from vice_driver.keys import ROW_RESTORE_1

from . import drive as drives, memmap


def _fingerprint(disk):
    result = blake2b()
    for key, track in sorted(disk.tracks.items()):
        result.update(bytes(key))
        fields = (
            (track.cells, track.weak)
            if isinstance(track, drives.Track)
            else (track.data, track.flags)
        )
        for field in fields:
            if field is not None:
                result.update(len(field).to_bytes(8, "little"))
                result.update(field)
    return result.digest()


@dataclass(frozen=True)
class _Mount:
    path: Path
    kind: str
    original: bytes
    fingerprint: bytes

    def flush(self, machine, unit):
        disk = drives.disk_of(machine, unit)
        fingerprint = _fingerprint(disk)
        if fingerprint == self.fingerprint:
            return self
        data = disk.to_image(self.kind)
        if self.path.read_bytes() != self.original:
            raise BinmonError(f"disk changed on host: {self.path}")
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as out:
            staged = Path(out.name)
            try:
                out.write(data)
                out.close()
                staged.chmod(self.path.stat().st_mode & 0o777)
                staged.replace(self.path)
            finally:
                staged.unlink(missing_ok=True)
        return _Mount(self.path, self.kind, data, fingerprint)


class MonitorIO:
    """Shared commands executed at instruction boundaries."""

    def __init__(self, machine):
        self.m = machine
        self._mounts = {}
        self._tap = None
        self._last_tap = (0, 0, RELEASE_NONE, 0)
        self._custom = 0
        self._frame_cycles = memmap.video(machine.ntsc).cycles_per_frame

    def _now(self):
        return self.m.cycle

    def keymatrix_set(self, keys):
        for row, col, value in keys:
            if row == ROW_RESTORE_1:
                self._custom = int(bool(value))
                self.m.set_restore(bool(value))
            elif row >= 0:
                self.m.set_key(row, col, bool(value))

    def keymatrix_release_all(self):
        if self._tap:
            self._release_tap(RELEASE_MANUAL)
        if self._custom:
            self.keymatrix_set([(ROW_RESTORE_1, 0, 0)])
        self.m.release_all()

    def keymatrix_tap(self, keys, mode=TAP_MODE_OBSERVED, frames=60):
        """Hold matrix keys until CIA1 observes a low bit or the timeout expires."""
        keys = tuple(map(tuple, keys))
        if (
            not 1 <= len(keys) <= 16
            or not 0 <= frames <= 65535
            or mode not in (TAP_MODE_FIXED, TAP_MODE_OBSERVED)
        ):
            raise BinmonError("invalid key tap")
        masks = bytearray(8)
        for r, c in keys:
            if not (0 <= r < 8 and 0 <= c < 8):
                raise BinmonError("tap needs matrix keys")
            masks[r] |= 1 << c
        if self._tap:
            self._release_tap(RELEASE_MANUAL)
        self.m._monitor_tap(list(masks), mode == TAP_MODE_OBSERVED)
        self._tap = self._now() + (frames or 60) * self._frame_cycles, keys

    def _release_tap(self, reason):
        total, sampled, observed = self.m._monitor_reads()
        keys = self._tap[1]
        if not observed:
            self.keymatrix_set((r, c, 0) for r, c in keys)
        self._last_tap = (
            total,
            sampled,
            RELEASE_OBSERVED if observed else reason,
            len(keys),
        )
        self._tap = None
        self.m._monitor_tap([0] * 8, False)

    def _run_to(self, end, *, boundary=False):
        if self._tap is not None:
            end = min(end, self._tap[0])
        self.m.run(end, boundary=boundary)
        if self._tap is not None and (
            self.m.cycle >= self._tap[0] or self.m._monitor_reads()[2]
        ):
            self._release_tap(RELEASE_TIMEOUT)

    def keymatrix_get(self):
        if self._tap:
            total, sampled, _ = self.m._monitor_reads()
            left = max(0, self._tap[0] - self._now()) // self._frame_cycles
            result = total, sampled, RELEASE_NONE, len(self._tap[1])
        else:
            left = 0
            result = self._last_tap
        return TapResult(self.m.keymatrix, self._custom, *result, left)

    @staticmethod
    def _slot(unit, drive):
        if drive or not 8 <= unit <= 11:
            raise BinmonError("expected IEC unit 8..11, drive 0")

    def attach_drive(self, path, unit=8, drive=0):
        """Bind an editable host image, preserving an attached drive's CPU."""
        from .images import disks

        self._slot(unit, drive)
        if not path:
            self.detach_drive(unit, drive)
            return
        location = Path(path).resolve()
        self._flush(unit)
        raw = location.read_bytes()
        kind, image = disks.parse(raw)
        if kind not in ("d64", "d71", "d81", "g64", "g71"):
            raise BinmonError(f"unsupported editable image {kind}")
        disk = disks.to_disk(kind, image, write_protect=False)
        if unit in self.m.drives:
            self.m._monitor_insert(unit, drives._media(disk, None))
        else:
            self.m.attach_drive(unit, disks.DRIVE_MODELS[kind], disk)
        self._mounts[unit] = _Mount(
            location, kind, raw, _fingerprint(drives.disk_of(self.m, unit))
        )

    def _flush(self, unit):
        if unit in self._mounts:
            self._mounts[unit] = self._mounts[unit].flush(self.m, unit)

    def flush_drive(self, path, unit=8, drive=0):
        self._slot(unit, drive)
        if unit not in self._mounts or Path(path).resolve() != self._mounts[unit].path:
            raise BinmonError("image not attached on this unit")
        self._flush(unit)

    def detach_drive(self, unit=8, drive=0):
        self._slot(unit, drive)
        self._flush(unit)
        if unit in self.m.drives:
            self.m._monitor_insert(unit, None)
        self._mounts.pop(unit, None)

    def close(self):
        if self._tap:
            self._release_tap(RELEASE_MANUAL)
        for unit in self._mounts:
            self._flush(unit)
