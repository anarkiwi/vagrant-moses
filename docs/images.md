# Disk images

`vagrant_moses.images` reads and writes Commodore disk images and turns them into the
media the native drives run on: `drive.Disk` (GCR cells by `(side, halftrack)`) and
`drive.MfmDisk` (1581 bytes by `(cylinder, head)`). It needs the `images` extra (numba
for the NBZ, P64 and CRC kernels, tqdm for progress bars).

```python
from vagrant_moses import images
from vagrant_moses.drive import Disk, Drive, MfmDisk

disk = Disk.from_image("game.d64")            # or bytes; kind sniffed from the content
disk = Disk.from_image(raw, kind="nib", seed=1, write_protect=True)
d81 = MfmDisk.from_image("work.d81")
images.load("any.g64")                        # Disk or MfmDisk, whichever the image holds

d = Drive("1541", disk=disk); ...             # run DOS or a loader against it
d.disk().to_image("g64")                      # what the drive wrote, as image bytes
d81.to_image("d81")

tracks, sectors = images.disk_stats(disk)     # per-track and per-header numpy records
```

## Formats

| kind | read | write | module | becomes |
|---|---|---|---|---|
| `d64` (35/40/42 tracks, ± error info) | yes | yes | `d64` | `Disk`, standard GCR |
| `d71` (± error info) | yes | yes | `d71` | `Disk`, side 1 headers carry tracks 36-70 |
| `d81` (± error info) | yes | yes | `d81` | `MfmDisk`, the 1581 `fmtrk` layout |
| `g64` / `g71` (with the SPS `EXT` block) | yes | yes | `g64` | `Disk`, each track's bytes as cells |
| `nib` (MNIB-1541-RAW) | yes | yes | `nib` | `Disk`, one revolution per capture |
| `nb2` (four passes at four densities) | yes | no | `nib` | `Disk`, the best pass at the header density |
| `nbz` (NIB or NB2 under BCL LZ77) | yes | yes | `nbz` | as NIB/NB2 |
| `p64` (P64-1541 flux pulses) | yes | yes | `p64` | `Disk`, weak pulses as weak cells |

`sniff(data_or_path)` names the kind: the `GCR-1541`/`GCR-1571`, `P64-1541` and
`MNIB-1541-RAW` signatures (NB2 when the file holds sixteen passes per table entry), then
the D64/D71/D81 sizes (from `media.GEOMETRY_BY_SIZE`), then an LZ77 stream that unpacks
to a NIB. Anything else raises `ValueError`.

Into media:

- D64/D71 are formatted as DOS formats them (`sector.format_track`: five-byte syncs,
  nine-byte header gap, the spare space shared between sectors) at each zone's density.
  Error info becomes bad sectors: 20 drops the header ID, 21 strips every sync of the
  track, 22 the data block ID, 23 and 27 break the checksums, 24 writes illegal GCR,
  29 changes the header's disk ID.
- G64 tracks keep their bytes, 8 cells a byte; the per-byte speed maps are not applied.
- NIB/NB2/NBZ captures are cut to one revolution (`cycle.find_cycle`, nybulah's
  `nib_to_g64`), starting at the sync before sector 0; killer tracks stay all ones,
  unformatted ones are kept at their nominal length.
- P64 pulses are timed by the read circuit at the track's estimated density
  (`p64.track_cells`); a weak pulse (strength below `STRONG`) is a weak cell.
- D81 tracks carry `MARK` on the `$A1` address-mark bytes.

Back to images (`Disk.to_image(kind)`, `MfmDisk.to_image("d81")`, `images.from_disk`):

- `g64`/`g71`: a track per halftrack 2-85 (others raise), its cells packed with the last
  partial byte completed from the start of the track, the speed zone the nearest to its
  length. Weak cells are written as they are.
- `d64`/`d71`: every track decoded (`g64_to_d64`/`g64_to_d71`), error info appended
  when a sector reads badly; `d64` grows to 40 tracks when a sector past 35 reads.
- `nib`/`nbz`: each track read from the index for a whole `0x2000`-byte capture.
- `p64`: a strong pulse per one cell, cells spread evenly over the revolution, weak
  cells as half-strength pulses.
- `d81`: the best read of every sector, error bytes when one reads badly.

## API

`vagrant_moses.drive`:

- `Disk.from_image(data_or_path, kind=None, *, rpm=300.0, seed=0, write_protect=None,
  progress=False) -> Disk`; `Disk.to_image(kind="g64") -> bytes`.
- `MfmDisk.from_image(data_or_path, kind=None, **same) -> MfmDisk`;
  `MfmDisk.to_image(kind="d81") -> bytes`.
- Either raises `ValueError` when the image holds the other kind of disk.

`vagrant_moses.images` (`disks`):

- `sniff(data_or_path) -> str`, `parse(data_or_path, kind=None) -> (kind, image)`,
  `load(data_or_path, kind=None, **kw) -> Disk | MfmDisk`,
  `to_disk(kind, image, rpm, seed, write_protect, progress)`,
  `from_disk(disk, kind, progress=False) -> bytes`; `KINDS`, `WRITABLE`;
  `DRIVE_MODELS`, each kind's drive model (`d71`/`g71` 1571, `d81` 1581, else 1541).
- `disks.g64_tracks`, `p64_tracks`, `disk_g64`, `disk_nib`, `disk_p64`, `mfm_d81`,
  `cell_bytes`, `is_nb2`: the steps of those.
- Each format: `D64 D71 D81 G64 G64Track Nib NibEntry P64 P64Track` and
  `read_*`/`write_*`; `lz_compress`, `lz_decompress`; the conversions `d64_to_g64`,
  `g64_to_d64`, `d71_to_g64`, `g64_to_d71`, `nib_to_g64`, `revolution_bytes`.

Track codecs:

- `gcr`: the 4-to-5 code (`GCR_ENCODE`, `GCR_DECODE`, `encode_bits`, `encode`,
  `decode_bits`, `decode`), `to_bits`, `to_bytes`, `runs_of_ones`, `sync_mask`,
  `speed_zone(track)`, `sectors_per_track(track)`, `bit_rate(zone)` (16 MHz /
  (4 * (16 - zone))), `bits_per_revolution(zone, rpm)`, `track_capacity(zone, rpm)`,
  `density(cells, rpm)` (the zone nearest a revolution of `cells`).
- `sector`: `SectorError` (the D64 error-info bytes and their DOS codes),
  `header_blocks`, `data_blocks`, `format_track`, `decode_track` (every header tried,
  the best read per sector kept), `merge_decodes`, `sync_headers`, `header_tracks`.
- `mfm`: cells and words (`cells`, `mfm_word`, `data_bits`, `is_sync`, `SYNC_CELLS`,
  `SYNC_BYTE_CELLS`), `find_marks`, `decode_track` (records in `SECTOR_DTYPE` with
  `Flag`s DELETED, ODD_SIZE, DUPLICATE, FOREIGN, TRUNCATED, GAP), `encode_track`,
  `SectorSpec`, `standard_layout`, `best_sectors`, `physical`, `logical`, `head_side`.
  `mfm.MfmTrack` is nybulah's decoded record track, not `drive.MfmTrack`.
- `crc`: `crc16(data, crc=PRESET)` (CRC-16-CCITT as the WD177x computes it), `TABLE`,
  `SYNC3` (the CRC of three `$A1`).
- `capture` and `cycle`: sync-framed byte captures and revolution finding for NIB.
- `p64`: besides the codec, the read circuit (`interval_bits`, `decode_flux`,
  `estimate_zone`, `bits_to_times`, `ROTATION_TICKS`), `track_times` and
  `read_track(track, revolutions=P64_WEAK_REVOLUTIONS, rng=0)`, which reads a track
  with weak pulses that many times.

## Track statistics

`images.disk_stats(disk, progress=False) -> (tracks, sectors)` and
`stats.track_stats(cells, side, halftrack, rpm, weak, disk_id)` survey GCR media.
`tracks` has one `stats.TRACK_DTYPE` row per track:

| field | meaning |
|---|---|
| `side halftrack half` | where; `half` for an odd halftrack |
| `cells zone std_zone` | revolution length, the density it implies, the standard zone of the track |
| `kind` | `TrackKind`: FORMATTED, KILLER (more than half sync), NO_SYNC, UNFORMATTED (syncs, no header) |
| `syncs sync_min sync_max sync_cells` | sync runs (ten or more ones) and their lengths |
| `headers header_track` | header blocks found, the most common track number among the good ones |
| `sectors expected ok missing` | distinct sectors of this track found, DOS's count, those reading OK, those absent |
| `bad_header bad_data no_data duplicates foreign odd` | headers flagged so (below) |
| `weak` | weak cells |

`sectors` has one `stats.SECTOR_DTYPE` record per header block: `pos` (the cell after its
sync), `track sector id`, `header_cells`/`data_cells` (cells from the end of its sync,
and of the next one, to the sync after), the `SectorError` reading it gives, and
`SectorFlag`s: BAD_HEADER (checksum or GCR), BAD_DATA (checksum), NO_DATA (no data block
after it), DUPLICATE (another good header with the same track and sector), FOREIGN
(another track's, or a sector number past DOS's count), SHORT_DATA (a sync inside the
data block), ODD_GAP (header-to-data distance off the standard by more than four bytes).
The BAM sector's header ID (`stats.disk_id`) makes other IDs error 29.

`images.mfm_stats(mfm_disk)` gives `MFM_TRACK_DTYPE` rows (`bytes marks records
sectors expected ok bad_id bad_data no_data no_id duplicates missing foreign odd_size
deleted odd_gap weak`) and `MFM_SECTOR_DTYPE` records (`mfm.SECTOR_DTYPE` with
`cylinder` and `head`).

## nybulah names

Each module keeps nybulah's names and signatures; switching is an import change.

| nybulah | vagrant-moses |
|---|---|
| `nybulah.formats.{d64,d71,d81,g64,nib,nbz,p64,convert}` | `vagrant_moses.images.{same}` |
| `nybulah.formats` (`D64`, `read_d64`, `d64_to_g64`, ... `G64Track`, `NibEntry`) | `vagrant_moses.images` |
| `nybulah.analysis.{gcr,crc,sector,capture,cycle}` | `vagrant_moses.images.{same}` |
| `nybulah.analysis.mfm` (media codec and decode) | `vagrant_moses.images.mfm` |
| `nybulah.analysis.flux.{ROTATION_TICKS,divider,interval_bits,decode_flux,estimate_zone,bits_to_times}` | `vagrant_moses.images.p64` |
| `nybulah.formats.image.P64_WEAK_REVOLUTIONS`, `from_p64`'s read | `p64.P64_WEAK_REVOLUTIONS`, `p64.read_track`; `p64.read_track_flux` adds the fired pulse times and index instants, and fits the zone to the fired pulses' intervals as `flux_capture` did |
| `convert._score` | `convert.score_cycle` |
| `capture._hidden` | `capture.hidden_syncs` |
| `mfm._WEIGHTS`, `mfm._build`, `mfm._layout_flags` | `mfm.WEIGHTS`, `mfm.build_track`, `mfm.layout_flags` |
| `nybulah.formats.image._is_nb2`, `MAGIC` | `disks.is_nb2`, `disks.sniff` |

Added here: `d64.D64_SIZES`, `d71.D71_SIZES`, `d81.D81_SIZES`, `d64.image_sizes`,
`fixed_geometry`, `split_image`; `convert.d71_to_g64`, `g64_to_d71`; `gcr.as_bytes`,
`gcr.density`; `p64.track_zone`, `track_cells`, `read_track`; `disks` and `stats`.

Left in nybulah: `formats.image` (`Capture`, `DiskImage`, `loads`/`load`,
`to_g64`/`to_d64`/`to_p64`, `info`), `assemble`, `mfmcap`, `scp`, `kryoflux`, `imd`;
the rest of `analysis.flux`; and from `analysis.mfm` the drive-side parts (`decode_ids`,
`decode_reads`, `status_error`, `size_code`, the `ST_*` bits, `BYTE_US`, `rle`/`unrle`,
`wd_write_track`, `wd_write_sector`, `plan_track`, `TrackPlan`, `compare_revolutions`,
`runs`, `read_track_view`, `false_syncs`).
