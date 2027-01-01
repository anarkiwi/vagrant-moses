# Disk images

`vagrant_moses.images` reads and writes Commodore disk images and turns them into the
media the native drives run on: `drive.Disk` (GCR cells by `(side, halftrack)`) and
`drive.MfmDisk` (1581 bytes by `(cylinder, head)`). It needs the `images` extra (numba
for the NBZ, P64 and CRC kernels, tqdm for progress bars).
See [1581 disk maps](mfm-map.md), [synthetic flux](flux-synthesis.md) and [listing files from a loaded disk](media.md#listing-and-mounting-one-capture).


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
| `scp` (SuperCard Pro flux) | yes | no | `scp` | `Disk`, the best revolution of each track |
| `kryoflux` (a set of `trackNN.S.raw` streams) | yes | no | `kryoflux` | `Disk`, the best revolution of each track |
| `imd` (ImageDisk, 250 kbps MFM tracks) | yes | no | `imd` | `MfmDisk`, each track laid out from its sectors |

`sniff(data_or_path)` names the kind: the `GCR-1541`/`GCR-1571`, `P64-1541`, `IMD ` and
`MNIB-1541-RAW` signatures (NB2 when the file holds sixteen passes per table entry), an
SCP header whose track table points inside the file, a zip holding KryoFlux stream files
(`disks.signature_kind`), then the D64/D71/D81 sizes (from `media.GEOMETRY_BY_SIZE`),
then an LZ77 stream that unpacks to a NIB. Anything else raises `ValueError`.

The G64, NIB, SCP, IMD and P64 layouts, the KryoFlux codes and blocks, the GCR codes and
zones and the MFM marks are
[retrochipformat](https://github.com/anarkiwi/retrochipformat)'s, which also parses and
writes those containers. Range coding P64 pulses, LZ77, decoding KryoFlux streams and
everything from cells or flux upwards is done here. An image that breaks its layout raises
`retrochipformat.layout.FormatError`, a `ValueError`: among them SCP images with the
extended flag or flux past the end of the file, IMD size codes above 7, and G64s with a
cut `EXT` block or a speed map of another length than its track.

`write_scp` resamples to 40 MHz, cuts each track at its index pulses and gives every track
as many revolutions as the one with the fewest. `write_imd` lists the sizes of a track's
sectors unless they are all one power of two from 128 to 16384.

A KryoFlux dump is a set of files, so `sniff`/`parse`/`load` take it as a directory
path, the path of one stream file (the streams sharing its name prefix in that
directory), a zip (bytes or path), or a `{name: bytes}` mapping
(`kryoflux.read_streams`); `parse` gives `{(cylinder, side): FluxTrack}`.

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
- SCP/KryoFlux flux is decoded at each track's estimated density (`image.flux_capture`),
  tracks placed by the layout their sector headers vote for (`image.choose_layout`:
  cylinders, half-cylinders or halftracks), and cut to their best revolution
  (`image.to_g64`). Two-sided captures give side 1 tracks (a 1571 disk; `DRIVE_MODELS`
  names 1541 for both kinds). Flux of an MFM disk is not decoded.
- D81 tracks carry `MARK` on the `$A1` address-mark bytes.
- IMD tracks are laid out from their sectors (`imd.specs`: data errors as bad data
  CRCs, unavailable data as a missing data field, gap 3 shrunk when the sectors
  overflow). The 1581's WD1772 reads any 250 kbps MFM layout, so IMD is a 1581 disk;
  FM or other data rates, or more sector bytes than a track holds, raise `ValueError`.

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
  `DRIVE_MODELS`, each kind's drive model (`d71`/`g71` 1571, `d81`/`imd` 1581, else
  1541).
- `disks.g64_tracks`, `p64_tracks`, `disk_g64`, `disk_nib`, `disk_p64`, `mfm_d81`,
  `cell_bytes`, `is_nb2`, `signature_kind`: the steps of those.
- Each format: `D64 D71 D81 G64 G64Track Nib NibEntry P64 P64Track` and
  `read_*`/`write_*`; `lz_compress`, `lz_decompress`; the conversions `d64_to_g64`,
  `g64_to_d64`, `d71_to_g64`, `g64_to_d71`, `nib_to_g64`, `revolution_bytes`.
- Flux and MFM images: `SCP`, `FluxTrack` (intervals and index times in sample clocks,
  `ticks()` in 16 MHz clocks normalised to 300 rpm), `read_scp`/`write_scp`,
  `scp.is_scp`; `read_stream`/`write_stream` (one KryoFlux stream), `read_streams`,
  `kryoflux.stream_sets`, `kryoflux.is_stream_set`; `Imd`, `ImdTrack`,
  `read_imd`/`write_imd`, `imd.to_tracks`, `imd.from_decodes`, `imd.specs`.

Captures, as nybulah analyses them (`image`, `mfmcap`; module-qualified, as their
`load`, `Capture` and `MfmDisk` differ from `images.load`, the `capture` module and
`drive.MfmDisk`):

- `image.Capture` (one read of a GCR track as bits, with its index, flux and
  sync-framed form) and `image.DiskImage` (captures by track key); `image.loads(bytes,
  name="", layout=None, progress=False)` and `image.load(path)` read any GCR kind (a
  directory or stream file as its KryoFlux set); `from_g64`, `from_nib`, `from_p64`,
  `from_d64`, `from_d71`, `from_scp`, `from_kryoflux`, `flux_capture`; `revolution`,
  `best_revolution`, `header_track`, `choose_layout`, `LAYOUTS`; `to_g64`, `to_d64`,
  `to_p64`, `info`, `track_name`.
- `mfmcap.MfmCapture` (Read Track revolutions or Read Address ID lists of one 1581
  track), `save_captures`/`load_captures` (versioned npz), `mfmcap.MfmDisk` (decoded
  tracks and ID lists by `(cylinder, head)`), `load_disk(path)` (D81, IMD, capture npz
  or directory), `decode_ids` (Read Address results as `mfm.SECTOR_DTYPE` records).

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
  `SYNC_BYTE_CELLS`), `size_code`, `BYTE_US`, `find_marks`, `decode_track` (records in `SECTOR_DTYPE` with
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

## Track classification

Five modules classify captured GCR tracks:

- `faults` finds decode failures.
- `regions` splits a revolution into intervals.
- `survey` measures each track of an image (one feature row per track).
- `scenarios` judges whole tracks from those rows.
- `diskmap` classifies the intervals of every revolution of every track.

They work on 0/1 bit arrays, byte-ready captures (`capture.ByteCapture`) and the
`image.DiskImage` of any image or capture.

**Faults** (`faults`). `gcr_faults(bits)` returns the decode failures of one
sync-framed stream. `stream_faults(streams)` fits several streams as one capture.
`capture_faults(capture, cycle=None)` covers every segment of a byte-ready capture.
Each returns a `FAULT_DTYPE` array:

| field | meaning |
|---|---|
| `segment` | the stream or segment the fault is in |
| `bit` | bit offset of the fault in that segment |
| `width` | width of the fault in bits |
| `shift` | bits lost (negative: gained), modulo 5 in `[-2, 2]` unless `exact` |
| `resynced` | decoding resumed after the fault |
| `exact` | `shift` was measured exactly |
| `kind` | `FaultKind` (below) |
| `byte` | buffer offset of the fault (`capture_faults` only) |

A hidden Markov model tracks the 5-bit code phase. A clean slot must hold a legal
code at its phase. A burst may hold anything, and decoding may resume after it at
another phase. Viterbi training fits the model (`code_valid(bits)` flags the legal
codes). Given a segmented `cycle`, a fault that is alone in its segment is measured
exactly against a clean copy of that segment one period away.

| `FaultKind` | meaning |
|---|---|
| `CORRUPT` | no shift |
| `SLIP` | one bit, or an exact shift other than 0 or ±8 |
| `BYTE` | exactly ±8 bits: a byte lost or gained |
| `AMBIGUOUS` | ±2 bits modulo 5 not measured exactly, or no resynchronisation |

**Intervals** (`regions`). `parse(bits) -> Revolution` splits one circular revolution
into the following:

- syncs (`sync_start`, `sync_len`)
- the block after each sync, by its first GCR byte (`Block` HEADER, DATA or OTHER;
  `block_kind`, `seg_len`, `hdr`, `valid`)
- data block checksums (`data`: a `DataBlocks`)
- the gap after each block's nominal width (`gaps`: a `Gaps`, with its bytes)
- runs of three or more zero cells (`zero_start`, `zero_len`)

`Revolution.killer` is true when one sync covers the whole revolution.
`Revolution.blocks` returns its `Blocks`. `gap_classes()` gives each gap's dominant
byte rotation class (`ROTATION_CLASS`).

Helpers:

- `ranges`, `chains`, `longest_chain`: interval arithmetic.
- `canonical(bits)`, `canonical_keep`: cut every sync to 10 ones, so captures that
  frame syncs differently compare equal.
- `agreement(ref, bits)`: FFT alignment, returning the agreeing fraction, z above
  chance, lag and mismatch mask.
- `windows`, `headers_ok`, `block_kinds`, `nominal_widths`.

`pair_blocks(a, b)` pairs the blocks of `a` with the blocks of one revolution `b`;
`a` may span several turns. It sweeps the rotation exactly, keeping the one where
blocks differ least from their nearest block. Blocks then pair as mutual nearest by
canonical position. The offset follows each pair, so sync-length error that builds
up around a revolution does not shift the pairing.

**Disk map** (`diskmap`). `classify(rev, key, disk_id, thr, read=True)` returns the
regions of one parsed revolution as `REGION_DTYPE` rows. Faults are located in reads
only (`read=False` for one-revolution images). `align(ref, rev) -> Alignment` maps
positions between two revolutions by their paired blocks. It compares each pair bit
by bit over the narrower nominal width, so gaps and write splices are not compared.
Revolutions without syncs are compared whole. `stability(regs, nrev, n)` sets
`Stability`:

| value | meaning |
|---|---|
| INTRINSIC | every revolution has a region of the same kind overlapping it |
| UNSTABLE | some revolutions lack it, or a disagreement overlaps it |
| TRANSIENT | over a framing shift of its own read |
| UNCONFIRMED | one revolution only |

**Measurements** (`survey`). `measure_image(image, pair=None,
revolution=best_revolution) -> Measured` picks each track's best revolution
(`image.best_revolution`) and parses it. `Measured` has:

- `rows`: one `TRACK_DTYPE` row per sorted track key. Each row holds the capture
  (`kind`, `cycle_len`, `cycle_z`, `in_window`, `hdr_period`), the syncs and illegal
  GCR (`n_sync`, `sync_min`, `sync_max`, `bad_span`), the headers and sectors
  (`n_hdr`, `hdr_track`, `n_sect`, `n_dupe`, `n_extra`, `id_mis`), the data blocks,
  the sector errors of the revolution and of the whole capture (`errors`,
  `errors_cap`), the gaps (`gap_top`, `gap_top_frac`), similarity to the next
  halftrack and track (`sim_half`, `sim_next`), multi-capture disagreement
  (`mp_disagree`, `mp_span`), and agreement with `pair` (a G64 of the same disk).
- `best`: per key, the capture, its revolution's bits and its `cycle.Cycle`.
- `parsed`: per key, `regions.parse` of that revolution.
- `ids`: `(format ID, BAM ID)` from track 18 sector 0 (`disk_ids`; -1 if unread).
- `spans()`: per-sync and per-gap columns (`spans`).

Helpers: `linear_headers` and `header_period` (the revolution length from repeated
headers in a linear capture), `Spectra` (FFT alignments with each spectrum computed
once), `fast_size`, `zone_track(key)` and `physical_track(key)`.

**Scenarios** (`scenarios`). `derive(rows, fmt)` returns derived columns: track,
whole, the standard sector count, linear, formatted, the length ratio, clean DOS and
the density the header period implies. `scenarios(rows, d, thr)` returns boolean
masks per scenario; the masks overlap. Among them are `killer`, `no_sync`,
`fat_track`, `half_track_data`, `half_track_crosstalk`, `long_sync`,
`nonstandard_density`, `illegal_gcr` and `header_track_mismatch`. `neighbour` reads
a column of the track some halftracks away. `ILLEGAL_FILL` marks the gap bytes that
hold three zero cells in a row.

**Disk map.** `disk_map(image, captures=None, bins=2048, thresholds=None,
progress=False) -> DiskMap` maps a whole image. It measures it with `measure_image`
and judges whole tracks with `derive` and `scenarios` (`TRACK_SCENARIOS` maps each
scenario to its `Kind`). `captures` are other images of the same disk, whose
revolutions are added.

`DiskMap` has the following:

- `regions`: rows of `track`, `rev`, `start_bit`, `end_bit` (which may pass the
  revolution length and wrap), `kind` (`Kind`), `cls` (`Cls`, via `KIND_CLASS`),
  `detail` and `stability`.
- `grid[row, bin]`: the highest class over each angular bin.
- `marks`: flags `UNSTABLE_MARK` and `FAULT_MARK` bins.
- `raster(rev=None, bins=None)` and `select(rev)`: one revolution's view.

Index-aligned tracks keep bit 0 at the index. Other tracks are rotated so the sync
before sector 0's header (else the longest sync) is at bit 0, and `aligned` is false
for them. `WIDE` marks the whole-track kinds.

The region kinds by class:

| class | kinds |
|---|---|
| STANDARD | `SYNC HEADER DATA GAP ZERO_SPAN` |
| DENSITY | `ZONE ZONE_MIXED ZONE_LABEL LONG_TRACK SHORT_TRACK HALF_TRACK FAT_TRACK` |
| GAP | `GAP_LONG GAP_SHORT GAP_FILL GAP_IRREGULAR` |
| SYNC | `SYNC_LONG SYNC_SHORT SYNC_IN_BLOCK NO_SYNC KILLER` |
| HEADER | `HDR_GCR HDR_CHECKSUM HDR_TRACK HDR_SECTOR HDR_DUPLICATE HDR_ID HDR_MARK ID_NO_DATA` |
| DATA | `DATA_GCR DATA_CHECKSUM DATA_SHORT DATA_ORPHAN DATA_MARK BLOCK_OTHER DATA_SIZE DATA_DELETED` |
| WEAK | `GAP_NOFLUX NOFLUX_SPAN DISAGREE UNFORMATTED` |
| FAULT | `CAPTURE_FAULT` |

`EMPTY` (class NONE) marks unused tracks.

**Thresholds.** `load_thresholds(path=None)` reads the outlier bounds for each
capture family (`linear`, `circular`) from a survey `summary.json` or a bare
thresholds file. The default is the packaged `thresholds.json`: clean-DOS quantiles
from nybulah's corpus survey. The bounds are `sync_short`, `sync_long`,
`ratio_short`, `ratio_long`, `bad_span`, `similar`, `multipass`, `gap_share`,
`{header,data}_gap_{short,long}` and `fill_classes`.

## Corpus surveys and repeated reads

`corpus.scan(root, out, workers=None, limit=None)` lists GCR images once, including
nested zip members. Use one output directory per input snapshot. Running it again
skips recorded items, including failures. Each part is written by atomic rename.
`corpus.load_survey(out)` combines the parts and adjusts image and track indices.
`corpus_stats.summarise(data)` reports distinct images, read failures, error
classes, clean-track thresholds and agreement between paired NIB and G64 images.

`mfmcap.compare_revolutions(tracks)` accepts decoded revolutions of one physical
track in read order. It returns sector agreement and half-open payload byte spans
that differ from the most frequent byte at each offset. Ties use the first read.
Repeated sector IDs are paired in rotational order. Only complete payloads of the
largest observed size for that ID and copy participate in byte comparisons.

## nybulah names

Each module keeps nybulah's names and signatures; switching is an import change.

| nybulah | vagrant-moses |
|---|---|
| `nybulah.formats.{d64,d71,d81,g64,nib,nbz,p64,convert}` | `vagrant_moses.images.{same}` |
| `nybulah.formats` (`D64`, `read_d64`, `d64_to_g64`, ... `G64Track`, `NibEntry`) | `vagrant_moses.images` |
| `nybulah.analysis.{gcr,crc,sector,capture,cycle,faults,regions,diskmap}` | `vagrant_moses.images.{same}` |
| `nybulah/thresholds.json` | `vagrant_moses/images/thresholds.json` |
| `nybulah.survey` per-image measurement (`measure_image`, `Measured`, `TRACK_DTYPE`, `linear_headers`, `header_period`, `disk_ids`, `Spectra`, `spans`, `fast_size`, `zone_track`, `physical_track`, `NIB_KINDS`, `BAM_TRACK`, `MAX_TRACK`, `ERROR_CODES`) | `vagrant_moses.images.survey` |
| `nybulah.scenarios.{derive,neighbour,scenarios,ILLEGAL_FILL,MAJORITY,LINEAR_KINDS,DOS_TRACKS,MAX_TRACK}` | `vagrant_moses.images.scenarios` |
| `nybulah.analysis.mfm` (media codec and decode) | `vagrant_moses.images.mfm` |
| `nybulah.analysis.flux.{ROTATION_TICKS,divider,interval_bits,decode_flux,estimate_zone,bits_to_times}` | `vagrant_moses.images.p64` |
| `nybulah.formats.image.P64_WEAK_REVOLUTIONS`, `from_p64`'s read | `p64.P64_WEAK_REVOLUTIONS`, `p64.read_track`; `p64.read_track_flux` adds the fired pulse times and index instants, and fits the zone to the fired pulses' intervals as `flux_capture` did |
| `convert._score` | `convert.score_cycle` |
| `capture._hidden` | `capture.hidden_syncs` |
| `mfm._WEIGHTS`, `mfm._build`, `mfm._layout_flags` | `mfm.WEIGHTS`, `mfm.build_track`, `mfm.layout_flags` |
| `nybulah.formats.image._is_nb2`, `MAGIC` | `disks.is_nb2`, `disks.sniff` |
| `nybulah.formats.{scp,kryoflux,imd,mfmcap}` | `vagrant_moses.images.{same}` |
| `nybulah.formats.image` (all but `from_nibbler`, `load_captures`, `CAPTURE_PATTERN`) | `vagrant_moses.images.image` |
| `nybulah.formats` (`Imd`, `ImdTrack`, `read_imd`, `write_imd`) | `vagrant_moses.images` |
| `nybulah.formats` (`Capture`, `DiskImage`, `info`, `load`, `loads`, `to_d64`, `to_g64`, `to_p64`) | `vagrant_moses.images.image` |
| `nybulah.formats` (`MfmCapture`, `MfmDisk`, `load_captures`, `load_disk`, `save_captures`) | `vagrant_moses.images.mfmcap` |
| `nybulah.analysis.mfm.size_code`, `BYTE_US` | `mfm.size_code`, `mfm.BYTE_US` |
| `nybulah.analysis.mfm.decode_ids` | `mfmcap.decode_ids` (`mfmcap.ST_CRC`, the `wd1772.CRCE` bit) |

Added here: `d64.D64_SIZES`, `d71.D71_SIZES`, `d81.D81_SIZES`, `d64.image_sizes`,
`fixed_geometry`, `split_image`; `convert.d71_to_g64`, `g64_to_d71`; `gcr.as_bytes`,
`gcr.density`; `p64.track_zone`, `track_cells`, `read_track`; `disks` and `stats`;
`scp.is_scp`, `kryoflux.read_streams`, `stream_name`, `stream_sets`, `is_stream_set`;
`image.from_d71`.

`image.loads` sniffs with `disks.sniff`, so it also reads D71 and takes a zip of
KryoFlux streams; D81 and IMD raise `ValueError` (they load with `mfmcap.load_disk`).
`image.load` takes a directory as a KryoFlux set only: nybulah's nibbler read records
(`from_nibbler`, `load_captures`) stay in nybulah. `image.track_zone` (a G64 track's
density) is not `p64.track_zone`.

Nybulah handles hardware capture records, drive-side WD177x operations, disk assembly,
visualisation and the survey CLI with its optional hardware reference.
