"""C64 active-window scanout and physical pixel provenance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from vice_driver.display import write_png

from .raster import CIA, COLOUR, ROM, VIC, Raster, capture
from .vicii import Sprites

Y, X = np.indices((200, 320))
LINE = Y + 51

#: uint8 [16, 3]: the RGB of each colour index, x64sc 3.10's default PAL palette as its
#: monitor's PALETTE_GET returns it.
PALETTE = np.frombuffer(
    bytes.fromhex(
        "000000 ffffff af3c58 7ef3d6 aa40f5 62d532 2c3dec ffff46"
        "b7631e 775300 ee7b95 626262 949494 b7ff86 7385ff cdcdcd"
    ),
    np.uint8,
).reshape(16, 3)


def _memory(addr):
    return np.where(addr & 0x7000 == 0x1000, ROM + (addr & 4095), addr)


def _bases(r, t):
    bank = (~r.value(CIA, t) & r.value(CIA + 2, t) & 3) << 14
    layout = r.value(VIC + 24, t)
    return bank | ((layout & 240) << 6), bank | ((layout & 14) << 10)


def _matrix(r):
    """Latch matrix fetch times and cell offsets until the next bad line."""
    lines = np.arange(48, 251)
    time = r.start + lines * r.timing.cycles_per_line
    ctrl = r.value(VIC + 17, time + 13)
    enabled = np.any(
        r.value(VIC + 17, time[0] + np.arange(r.timing.cycles_per_line)) & 16
    )
    bad = enabled & (lines <= 247) & (lines % 8 == ctrl % 8)
    row = np.maximum.accumulate(np.where(bad, lines, -1))
    rc = lines - row
    advance = (rc == 7) & (row >= 0)
    base = (np.cumsum(advance) - advance) * 40
    opened = np.where(ctrl & 8, lines == 51, lines == 55) & (ctrl & 16 != 0)
    closed = np.where(ctrl & 8, lines == 251, lines == 247)
    visible = np.maximum.accumulate(opened * lines) > np.maximum.accumulate(
        closed * lines
    )
    return tuple(a[3:, None] for a in (row, base, rc, visible))


@dataclass
class Frame:
    """Palette indices and the source addresses and fetch times for each pixel."""

    raster: Raster
    pixels: np.ndarray
    sources: dict
    regions: dict

    def write_png(self, path, palette=PALETTE):
        """Write the pixels to ``path`` as a PNG in ``palette`` (uint8 [16, 3] RGB)."""
        height, width = self.pixels.shape
        rgb = np.asarray(palette, np.uint8)[self.pixels]
        write_png(str(path), width, height, rgb.tobytes())

    def pixel(self, x, y):
        """Physical bytes behind one pixel and the bus writes that supplied them."""
        if not (0 <= x < 320 and 0 <= y < 200):
            raise ValueError("pixel outside 320x200 window")
        sources = {}
        for name, (addresses, cycles) in self.sources.items():
            addr = int(addresses[y, x])
            if addr < 0:
                continue
            cycle = int(cycles[y, x])
            value, index = self.raster.read(addr, cycle)
            write = None
            if index >= 0:
                row = self.raster.log[index]
                write = {k: int(row[k]) for k in row.dtype.names}
            if addr >= ROM:
                device, address = "chargen", addr - ROM + 4096
            elif addr >= CIA:
                device, address = "cia2", addr - CIA + 0xDD00
            elif addr >= COLOUR:
                device, address = "colour", addr - COLOUR + 0xD800
            elif addr >= VIC:
                device, address = "vic", addr - VIC + 0xD000
            else:
                device, address = "ram", addr
            sources[name] = dict(
                device=device,
                address=address,
                value=int(value),
                cycle=cycle,
                writer=write,
            )
        return dict(x=x, y=y, colour=int(self.pixels[y, x]), sources=sources)

    def intervals(self):
        """Scanline rectangles sharing a display role, base address and extent."""
        for name, (bases, size) in self.regions.items():
            sizes = np.broadcast_to(size, bases.shape)
            layout = np.where(bases < 0, -1, (bases << 16) | sizes)
            rows = np.r_[
                0, np.flatnonzero(np.any(layout[1:] != layout[:-1], axis=1)) + 1, 200
            ]
            for y, end in zip(rows, rows[1:]):
                row = bases[y]
                cols = np.r_[0, np.flatnonzero(np.diff(layout[y])) + 1, 320]
                for x, right in zip(cols, cols[1:]):
                    if row[x] >= 0:
                        addr = int(row[x])
                        rom = addr & 0x7000 == 0x1000
                        yield dict(
                            role=name,
                            base=addr,
                            size=int(sizes[y, x]),
                            device="chargen" if rom else "ram",
                            first_line=int(y + 51),
                            last_line=int(end + 50),
                            x=int(x),
                            width=int(right - x),
                        )


def _graphics(r, clock):
    row, base, rc, open_y = _matrix(r)
    ctrl = r.value(VIC + 22, clock)
    sx = X - (ctrl & 7)
    wide = ctrl & 8 != 0
    border = ~(open_y & (wide | ((X >= 7) & (X < 311))))
    active = (sx >= 0) & (rc < 8) & ~border
    col = np.maximum(sx, 0) // 8
    cell = (base + col) & 1023
    c = r.start + np.maximum(row, 48) * r.timing.cycles_per_line + 14 + col
    g = r.start + LINE * r.timing.cycles_per_line + 15 + col
    screen, _ = _bases(r, c)
    _, glyph = _bases(r, g)
    matrix = _memory(screen + cell)
    code = r.value(matrix, c)
    ink = r.value(COLOUR + cell, c) & 15
    mode = r.value(VIC + 17, g)
    bitmap = mode & 32 != 0
    extended = mode & 64 != 0
    multi = (ctrl & 16 != 0) & (bitmap | (ink >= 8))
    font = np.where(bitmap, glyph & 0xE000, glyph)
    offset = np.where(bitmap, cell, np.where(extended, code & 63, code)) * 8 + (rc & 7)
    addr = _memory(font + offset)
    data = r.value(addr, g)
    bit = 7 - sx % 8
    pen = np.where(multi, data >> (bit & ~1) & 3, data >> bit & 1)
    bg = VIC + 33 + np.where(extended, code >> 6, 0)
    colour = np.where(bitmap, np.where(pen == 0, code & 15, code >> 4), ink)
    colour = np.where(
        multi,
        np.where(
            bitmap,
            np.select([pen == 1, pen == 2], [code >> 4, code & 15], default=ink),
            ink & 7,
        ),
        colour,
    )
    reg = np.where(
        (pen == 0) & (~bitmap | multi),
        bg,
        np.where(multi & ~bitmap & ((pen == 1) | (pen == 2)), VIC + 33 + pen, -1),
    )
    reg = np.where(border, VIC + 32, np.where(active, reg, VIC + 33))
    pixels = np.where(reg >= 0, r.value(np.maximum(reg, 0), clock) & 15, colour)
    pixels[active & extended & (bitmap | (ctrl & 16 != 0))] = 0
    foreground = active & (pen >= np.where(multi, 2, 1))
    sources = {
        "layout": (np.where(active, VIC + 24, -1), g),
        "bank": (np.where(active, CIA, -1), g),
        "bank_direction": (np.where(active, CIA + 2, -1), g),
        "screen_layout": (np.where(active, VIC + 24, -1), c),
        "screen_bank": (np.where(active, CIA, -1), c),
        "mode": (np.where(active, VIC + 17, -1), g),
        "scroll": (np.full_like(X, VIC + 22), clock),
        "screen": (np.where(active, matrix, -1), c),
        "colour": (np.where(active & (~bitmap | multi), COLOUR + cell, -1), c),
        "charset": (np.where(active & ~bitmap, addr, -1), g),
        "bitmap": (np.where(active & bitmap, addr, -1), g),
        "palette": (reg, clock),
    }
    bitmap_rom = (font & 0x6000 == 0) & (offset >= 4096)
    regions = {
        "screen": (np.where(active, screen, -1), 1000),
        "charset": (
            np.where(active & ~bitmap, font, -1),
            np.where(extended, 512, 2048),
        ),
        "bitmap": (
            np.where(active & bitmap, font + np.where(bitmap_rom, 4096, 0), -1),
            np.where(font & 0x6000 == 0, np.where(bitmap_rom, 3904, 4096), 8000),
        ),
    }
    return Frame(r, pixels.astype(np.uint8), sources, regions), foreground, border


def _rows(r):
    regs = bytearray(64)
    sprites = Sprites(regs)
    lines = np.arange(250)
    at = r.start + lines * r.timing.cycles_per_line
    start = 54 + int(r.timing.cycles_per_line == 65)
    values = r.value(VIC + np.arange(24), at[:, None] + start).astype(np.uint8)
    offsets = np.full((250, 8), -1)
    if values[:, 21].any():
        for line, registers in enumerate(values):
            regs[:24] = registers.tobytes()
            sprites.update_mc()
            sprites.update_mc_base()
            sprites.check_dma(line)
            sprites.check_exp()
            sprites.check_display()
            for i in range(8):
                if sprites.dma & (1 << i):
                    offsets[line, i] = sprites.mc[i]
    return offsets[50:]


def _overlay(frame, clock, fg, border):
    r = frame.raster
    rows = _rows(r)
    if not (rows >= 0).any():
        return
    occupied = border.copy()
    palette = frame.sources["palette"][0]
    owner = np.full_like(X, -1)
    pattern = np.full_like(X, -1)
    pointers = np.full_like(X, -1)
    dma = np.zeros_like(X)
    fetch = np.zeros_like(X)
    for i in range(8):
        row = rows[:, i, None]
        if np.all(row < 0):
            continue
        mask = 1 << i
        x = (
            r.value(VIC + 2 * i, clock)
            + np.where(r.value(VIC + 16, clock) & mask, 256, 0)
            - 24
        )
        sx = (X - x) // (1 + ((r.value(VIC + 29, clock) & mask) != 0))
        visible = (row >= 0) & (sx >= 0) & (sx < 24) & ~occupied
        t = (
            r.start
            + (LINE - 1) * r.timing.cycles_per_line
            + 57
            + int(r.timing.cycles_per_line == 65)
            + 2 * i
        )
        screen, _ = _bases(r, t)
        pointer = _memory(screen + 1016 + i)
        base = (screen & 0xC000) + 64 * r.value(pointer, t)
        byte = sx.clip(0, 23) // 8
        addr = _memory(base + np.maximum(row, 0) + byte)
        at = t + (byte != 0)
        data = r.value(addr, at)
        bit = 7 - sx % 8
        multi = r.value(VIC + 28, clock) & mask != 0
        pen = np.where(multi, data >> (bit & ~1) & 3, (data >> bit & 1) * 2)
        solid = visible & (pen != 0)
        occupied |= solid
        show = solid & ~(fg & (r.value(VIC + 27, clock) & mask != 0))
        reg = VIC + np.select([pen == 1, pen == 3], [37, 38], default=39 + i)
        frame.pixels[show] = r.value(reg, clock)[show] & 15
        palette[show] = reg[show]
        owner[show] = i
        pattern[show] = addr[show]
        pointers[show] = pointer[show]
        dma[show] = t[show]
        fetch[show] = at[show]
        frame.regions[f"sprite{i}"] = (
            np.where((row >= 0) & (sx >= 0) & (sx < 24) & ~border, base, -1),
            63,
        )
    frame.sources.update(
        sprite=(pattern, fetch),
        pointer=(pointers, dma),
        sprite_x=(np.where(owner >= 0, VIC + owner * 2, -1), clock),
    )


def render(raster):
    """Reconstruct the VIC-II 320 by 200 active window of a captured frame."""
    clock = raster.start + LINE * raster.timing.cycles_per_line + 16 + X // 8
    frame, fg, border = _graphics(raster, clock)
    _overlay(frame, clock, fg, border)
    return frame


def screenshot(machine, path=None, palette=PALETTE):
    """The :class:`Frame` native ``machine`` draws next in full, written to ``path``, if
    any, as :meth:`Frame.write_png` does. It is drawn on a clone: ``machine`` and what it
    records are as before."""
    frame = render(capture(machine.clone()))
    if path is not None:
        frame.write_png(path, palette)
    return frame
