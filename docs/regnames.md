# Hardware register names: `vagrant_moses.regnames`

Pure-data register tables per device model, for consumers that print hardware
accesses by name (deity-informant's C printer through its `devices=` interface).
No C64 logic is needed on the consumer side.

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
