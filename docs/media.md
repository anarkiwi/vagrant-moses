# Release media

`vagrant_moses.media` turns csdb-style downloads into the C64 files inside them,
natively and without VICE.

## Walking nested media

`iter_prgs(name, data, on_error=None, disks=True, *, tapes=True) -> Iterator[(path, bytes)]`
recurses through any nesting of:

| container | detected by | yields |
|---|---|---|
| gzip | `1f 8b` magic | the decompressed member (`.gz` dropped from the name) |
| zip | `PK\3\4` magic | every non-directory member |
| CRT | `C64 CARTRIDGE   ` | complete cartridge image |
| TAP | `C64-TAPE-RAW`, `C16-TAPE-RAW` or a `.tap` extension | [KERNAL programs, fast-loader PRGs and unreadable section reports](tap-files.md) |
| disk image | size (see below), or a `.d64`/`.d71`/`.d81` extension | every closed PRG |
| GCR or flux image | G64/G71, P64, NIB or SCP signature, or a `.g64`/`.g71`/`.nib`/`.nbz`/`.p64`/`.scp` extension | every closed PRG of its sectors decoded to a D64 (D71 if two-sided); `gcr_sectors(data)` gives those bytes |
| KryoFlux streams in a zip | `trackNN.S.raw` member names, one disk per name prefix | every closed PRG, as for a GCR image, under `zip/prefix/` |
| MFM image | `IMD ` signature, or an `.imd` extension | every closed PRG of its sectors decoded to a D81; `mfm_sectors(data)` gives those bytes |
| `.t64` tape | `C64` signature | every normal tape file, load address prepended |
| PC64 `.p00` | `C64File\0` signature | the wrapped file |

The CRT, TAP, T64, P00, CBM DOS, G64, NIB, SCP, IMD and P64 layouts and the PETSCII tables are
[retrochipformat](https://github.com/anarkiwi/retrochipformat)'s.

Anything else is a leaf and is yielded as-is. Paths join container names with
`/`, e.g. `release.zip/disk.d64.gz` → `release.zip/disk.d64/TUNE`.
`disks=False` yields disk images (and stream files) whole instead of opening them.

Errors: an unreadable member (bad zip/gzip, truncated image, missing
directory) goes to `on_error(path, exc)` and iteration continues; without a
handler it raises. A disk file cut short by a broken sector link is still
yielded and is also passed to `on_error`.

## Listing and mounting one capture

Pass the result of `disks.load` directly to `iter_prgs` to use the same decoded
tracks for file selection and drive emulation.

```python
from vagrant_moses import media
from vagrant_moses.images import disks

disk = disks.load("capture.scp")
programs = dict(media.iter_prgs("capture", disk))
machine.attach_drive(8, "1541", disk)
```

`gcr_sectors(disk)` and `mfm_sectors(disk)` also accept a loaded `drive.Disk`
or `drive.MfmDisk`, respectively. They read the current tracks each time.
With a loaded disk, `disks=False` yields the D64, D71 or D81 sector image.

## Disk images

`read_disk(data, geom=None) -> [MediaFile]` lists every closed file (DEL, SEQ,
PRG, USR, REL) in directory order, with its `name`, `data`, `ftype`, `locked`
bit and `error`. The geometry comes from the image size; an error-info block
adds one byte per sector.

| geometry | tracks | sectors per track | directory | sizes |
|---|---|---|---|---|
| `d64` | 35 | 21/19/18/17 zones | 18/1 | 174848, 175531 |
| `d64-40` | 40 | zones, 36–40 at 17 | 18/1 | 196608, 197376 |
| `d64-42` | 42 | zones, 36–42 at 17 | 18/1 | 205312, 206114 |
| `d71` | 70 | zones repeated for side 2 (36–70) | 18/1 | 349696, 351062 |
| `d81` | 80 | 40 | 40/3 | 819200, 822400 |

The chain rules follow the drive (VICE `vdrive`):

- A terminal sector (link track 0) holds data up to the index in its second link
  byte. An index below 2 means the whole sector.
- A link to an impossible track or sector, or back to a sector already read, ends
  the file after the sectors read so far. `MediaFile.error` names the cause.
- The BAM is not consulted.

## Tapes

`read_t64(data)` reads the directory's start address and data offset for each
entry. End addresses are often 0 or a fixed wrong value in the wild, so the
length is clamped to the gap before the next file's offset (or the end of the
image).

## Charsets

`CHARSETS` maps `"ascii"`, `"petscii"` and `"screen"` to 256-character strings turning
a byte into a printable character, `.` for anything without one: printable ASCII as
itself; unshifted PETSCII with letters as their case pair (`$41-$5A`
lower case, `$61-$7A` and `$C1-$DA` upper case); screen codes in the character ROM's order, the reversed
codes `$80-$FF` as their plain ones. `decode_text(data, charset="petscii")` renders
`data` through one.

`encode_text(text, charset="petscii")` is its inverse, with the same rule for case: lower
case gives the unshifted letters (PETSCII `$41-$5A`, screen codes `$01-$1A`), upper case the
shifted ones (`$C1-$DA`, `$41-$5A`). The power-on character set shows the unshifted letters
as capitals, so encode `text.lower()` for a program that prints `HELLO` with it. Screen codes
are the plain, unreversed ones. A character the charset lacks raises `ValueError`.

## Command line

```bash
pip install "vagrant-moses[cli]"
vagrant-moses media extract dl/ -o prg/ > prg_index.txt
```

Each source file, or every file under a source directory, is extracted under
`-o`. Path components are reduced to `[A-Za-z0-9._+-]`, and repeated paths get a
`~N` suffix. Each written file prints `sha256 size $load path`. Errors go to
stderr, and the exit status is 1 if there were any.

## Checking against VICE

`scripts/c1541_crosscheck.py SRC...` extracts every disk image found under SRC
with both the native reader and `c1541 -extract`, and prints each file that only
one of them found. The remaining differences come from c1541 itself:

- it cannot write host files whose names contain `/` or `:`, or duplicate names;
- it aborts with a false "cyclic T/S chain" error on long or cross-linked chains.


## Whole cartridges and tapes

`media.iter_leaves(name, data, on_error=None)` yields `(path, bytes, kind)` through
nested archives. The kinds `crt` and `tap` preserve complete images for attaching
to a machine. Other leaves use `prg`, including files extracted from T64.
`iter_prgs(..., tapes=False)` provides the same payloads as pairs.

## Directory metadata and writing files

```python
from vagrant_moses import media

image = media.format("d64", "DEMO", "01")
program = b"\x01\x08\x00\x00"
media.write_file(image, "HELLO", program)
directory = media.read_directory(image)
print(directory.name, directory.disk_id, directory.dos_type, directory.blocks_free)
for entry in directory.entries:
    print(entry.name, entry.track, entry.sector, entry.blocks)
wrapped = media.write_p00("HELLO", program)
```

`read_directory` follows directory links only. It retains DEL rows, open files
and named scratched slots in order. Each entry has a padded 16-byte `raw_name`,
the original `type_byte`, `ftype`, `closed`, `locked`, `side_track`, `side_sector`
and `record_length`. Block counts come from the slots and free space from the
BAM, excluding the directory track and its counterpart on D71 side two.

`format` accepts a Geometry or its name and returns a bytearray. Extended D64
images use the Speed DOS BAM at $AC. Supply PETSCII bytes or strings with
one Latin-1 character per byte, up to 16 for names and exactly two for the ID.
`write_file` updates and returns the same bytearray. Use nonempty data and
`ftype="PRG"` (default), `"SEQ"` or `"USR"`. Include the PRG load address.
The writer checks the BAM counts and plans allocation before changing the disk.
Duplicate names and exhausted file or directory space raise `MediaError`.

The compressed `tests/data/c1541.*.gz` images contain original test data
formatted and written by VICE 3.10. The media tests also run live comparisons
through `tools/dev/c1541`. Docker fetches the pinned `anarkiwi/headlessvice`
image on first use. The launcher caches its executable and runtime libraries
in `build/` by image digest. The dev runner prepares this cache on the host
so the test container needs no Docker socket.

## Reproducible capture inputs

The images extra provides capture generators in `vagrant_moses.images.synth`.
Use `simulate_capture(bits, length, start=0, noise=0, weak=None, rng=None)`
to read a circular bit track. A weak region is a pair of bit offset and
length. Pass the stream to `byte_capture(stream, nbytes, rng=seed)` to
model byte-ready framing and sync length errors. The `phase` keyword of
`simulate_flux` sets the transition offset in cells, defaulting to 0.25.

For cross-tool survey comparisons, `vagrant_moses.images.samples.survey_nib()`
returns a synthetic NIB with DOS tracks, sector and tail faults, repeated
tracks, noise, a killer track and a track without sync. `survey_track(18)`
returns the corresponding formatted GCR bytes. `weak_nb2()` returns a
four-pass NB2 sample with a weak region on that track. Serialize either
image with `write_nib`.
