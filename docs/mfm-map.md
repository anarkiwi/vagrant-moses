# 1581 disk maps

`images.image.load` and `loads` decode D81 and IMD into an
`images.mfmcap.MfmDisk`. The same `disk_map` function accepts that object, an
`images.imd.Imd`, or the `drive.MfmDisk` used by a drive.

```python
from vagrant_moses.images import image
from vagrant_moses.images.diskmap import disk_map

result = disk_map(image.load("disk.imd"), progress=True)
for row in result.tracks[~result.tracks["standard"]]:
    print(row["cylinder"], row["head"], row["sectors"], row["expected"],
          row["bad_id"], row["bad_data"], row["rnf"])
```

The map has one row per supplied cylinder and physical head. The key is
`2 * cylinder + head`. Both start at zero. The side in a 1581 sector ID is
`1 - head`. Region offsets count decoded data bits from index, eight per byte.
For multiple Read Track revolutions, counts describe the first revolution,
the raster combines all reads, and `standard` requires every read to pass.

* `sectors` counts distinct local IDs with a valid CRC. The DOS layout has ten
  sectors numbered 1 through 10 with 512 data bytes each. `ok` counts readable
  sectors. `missing` counts absent or unreadable IDs, `extra` counts redundant
  or foreign valid IDs, and `rnf` adds missing IDs and missing data fields.
* `bad_id` and `bad_data` count CRC failures. `odd_size`, `deleted`,
  `interleave` and `odd_gap` describe layout anomalies. The interleave check
  compares cyclic ID order on complete tracks and accepts rotation.
* The packaged `thresholds.json` MFM profile uses ImageDisk mode 5, 250 kbit/s,
  sequential sector order and a one-byte splice tolerance around the DOS
  formatter's ID and data gaps. The index gap absorbs track padding.
  Supply a modified `load_thresholds()` dictionary as `thresholds=` to override it.

D81 and IMD store sectors. Their gaps and positions come from the reconstructed
layout. IMD mode supplies the recorded rate. Analysis can display foreign modes
and oversized layouts even when the drive loader rejects them. On drive media
the rate follows revolution length and spindle RPM. Read Track captures assume
300 RPM. Read Address lists alone lack the data fields needed for a track map.
