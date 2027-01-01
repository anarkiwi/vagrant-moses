# Hardware register names: `vagrant_moses.regnames`

Pure-data register tables per device model, for consumers that print hardware
accesses by name (deity-informant's C printer through its `devices=` interface).
No C64 logic is needed on the consumer side. The registers, mirrors, composite values and
bit fields are [retrochipmap](https://github.com/anarkiwi/retrochipmap)'s; the values in
words are this module's.

## Tables

`DEVICES` maps `"SID"`, `"VIC"`, `"CIA1"`, `"CIA2"` to a `Device(name, entries, groups, mirrors)`.

- `Entry(addr, name, width)`: one register at an absolute canonical address.
- `Group(base, stride, count, fields)`: field `i` of item `k` is at `base + k*stride + i`.
  `fields` are full names; the printer emits `NAME(k)`. SID has one group, base `$D400`,
  stride 7, count 3, fields `SID_V_FREQ_LO SID_V_FREQ_HI SID_V_PW_LO SID_V_PW_HI SID_V_CTRL SID_V_AD SID_V_SR`.
- `Mirror(lo, hi, base, stride)`: addresses `lo..hi` repeat the `stride` registers at `base`.

| Device | Registers | Mirrors |
| --- | --- | --- |
| SID | voice group, `SID_FC_LO SID_FC_HI SID_RES_FILT SID_MODE_VOL`, read `SID_POTX SID_POTY SID_OSC3 SID_ENV3` | every `$20` over `$D400-$D7FF` |
| VIC | `VIC_SP0X`..`VIC_SP7Y`, `VIC_MSIGX`, `VIC_SCROLY`, `VIC_RASTER`, `VIC_VICIRQ`, `VIC_IRQMSK`, `VIC_EXTCOL`, `VIC_BGCOL0`-`3`, `VIC_SP0COL`-`7` ($D000-$D02E) | every `$40` over `$D000-$D3FF` |
| CIA1 / CIA2 | `PRA PRB DDRA DDRB TALO TAHI TBLO TBHI TOD10 TODSEC TODMIN TODHR SDR ICR CRA CRB` prefixed `CIA1_` / `CIA2_` | every `$10` over `$DC00-$DCFF` / `$DD00-$DDFF` |

Names are unique across devices (checked by the tests). Addresses a device decodes but
does not name (`$D41D-$D41F`, `$D02F-$D03F`) are unnamed.

## Lookup

```python
from vagrant_moses.regnames import lookup

lookup(0xD5E4)   # Register(name='SID_V_CTRL', index=0, canonical=0xD404)
lookup(0xD40B)   # Register(name='SID_V_CTRL', index=1, canonical=0xD40B)
lookup(0xDDFD)   # Register(name='CIA2_ICR', index=None, canonical=0xDD0D)
lookup(0xD800)   # None
```

`lookup(addr)` returns `Register(name, index, canonical)` with mirrors resolved, `index`
the group item (voice) or `None`, and `canonical` the unmirrored address; `None` when
`addr` is not a named register. `device_names(device)` lists every name a device defines.

`describe(addr, value)` says in words what writing the byte `value` to C64 register
`addr` sets, mirrors resolved. It covers the CPU port `$0001` (as if every bit were an
output), `VIC_SCROLY`, `VIC_SPENA`, `VIC_SCROLX`, `VIC_VMCSB`, `VIC_VICIRQ`, `VIC_IRQMSK`,
`SID_V_CTRL`, `SID_MODE_VOL` and both CIAs' `ICR`, `CRA` and `CRB`; any other address is
`None`. `VIC_VICIRQ` is worded as the mask with the same bits, though writing it
acknowledges those sources.

```python
from vagrant_moses.regnames import describe

describe(0x0001, 0x37)   # 'BASIC in, KERNAL in, I/O in, cas motor off'
describe(0xD011, 0x1B)   # 'ECM off, text, DEN, 25 rows, yscroll=3'
describe(0xD5E4, 0x21)   # 'SAW GATE'
describe(0xD020, 0)      # None
```

## Composite SID values

`value_part(addr)` resolves a physical SID byte, including mirrors, to
`ValuePart(name, width, shift, mask)`. Other addresses return `None`.
`width` counts bits in the logical value. Each byte contributes
`(byte & mask) << shift`. Use `lookup(addr).index` to distinguish voices.

| Logical field | Width | Low register bits | High register bits |
| --- | ---: | --- | --- |
| `SID_V_FREQ` | 16 | `$FF` at bit 0 | `$FF` at bit 8 |
| `SID_V_PW` | 12 | `$FF` at bit 0 | `$0F` at bit 8 |
| `SID_FC` | 11 | `$07` at bit 0 | `$FF` at bit 3 |

The [MOS 6581 register map, table 1](https://www.cpcwiki.eu/imgs/9/9d/Mos_6581_sid.pdf#page=3)
defines the bit positions. Byte significance is independent of bus order.
Keep each physical write in its observed order, including the original bits
outside the mask. A write to one byte alone leaves the other byte unchanged.

## Packed register bits

`bit_fields(addr)` returns a tuple of `BitField(name, mask)` for packed SID
control, envelope, resonance/routing and mode/volume registers. Each mask
uses the original bit positions. For example, the fields of `$D417` are
`SID_RESONANCE` (mask `$F0`) and `SID_FILTER_ROUTING` (mask `$0F`).
The high bit of `$D418` has its own `SID_VOICE3_OFF` field.
Mirrors resolve to the same fields. Other bytes return an empty tuple.

## Disk drives

`DRIVES` maps `"1541"`, `"1571"`, `"1581"` to each drive's devices, in the drive's own
address space; `lookup(addr, drive)` resolves `addr` there instead of the C64's.

| Drive | Device | Base | Registers | Mirrors |
| --- | --- | --- | --- | --- |
| 1541, 1571 | `VIA1`, `VIA2` | `$1800`, `$1C00` | `PB PA DDRB DDRA T1CL T1CH T1LL T1LH T2CL T2CH SR ACR PCR IFR IER PANH` (`VIA_NAMES`) | every `$10` over `$1800-$1BFF` / `$1C00-$1FFF`; on the 1541 also `$3800`, `$5800`, `$7800` / `$3C00`, `$5C00`, `$7C00` |
| 1571 | `WD`, `CIA` | `$2000`, `$4000` | WD1770 `STATUS TRACK SECTOR DATA`; the CIA's `CIA_NAMES` | the WD every 4 over `$2000-$3FFF`; the CIA every `$10` over `$4000-$7FFF` |
| 1581 | `CIA`, `WD` | `$4000`, `$6000` | as the 1571's | the CIA every `$10` over `$4000-$5FFF`; the WD every 4 over `$6000-$7FFF` |
| 1541, 1571 | `DOS` | `$0000`, `$0300` | job codes `JOB0`-`5`, `TRACK0 SECTOR0`..`TRACK5 SECTOR5` (`$06-$11`), buffers `BUF0`-`4` (`$0300-$07FF`, a page each) | none |

`symbols(drive=None)` is `{name: address}` of every register the C64 (or the drive)
names, a group's registers as `NAMEk` per item (`SID_V_CTRL2` is `$D412`).

`names(roms=("kernal", "basic"), sids={0xD400: "SID"})` is `{address: name}` of what the
C64 gives a program, one unique identifier per address, to label a disassembly with:

| what | names |
| --- | --- |
| chip registers | as `symbols()`; a SID at each base of `sids`, with its prefix: `0xD500: "SID2"` gives `SID2_V_CTRL0` at `$D504` |
| CPU port, colour RAM | `CPU_DDR`, `CPU_PORT`, `COLOUR_RAM` |
| BASIC and KERNAL variables | `memmap.RAM_CELLS`, at their first address |
| vectors | `memmap.RAM_VECTORS` (`CINV`), `CPU_NMI_VECTOR`, `CPU_RESET_VECTOR`, `CPU_IRQ_VECTOR` |
| the high byte of a two-byte cell or vector | `NAME_HI` |
| `"kernal"` in `roms` | the jump table (`CHROUT`), other routines as `KERNAL_CLSR` |
| `"basic"` in `roms` | `BASIC_ERROR` |

A ROM's names hold only where it is banked in: for code that lies in the RAM under one, leave
it out of `roms` or let the program's own labels replace them (`names() | own`).
