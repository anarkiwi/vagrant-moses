"""One image decode for directory extraction and drive attachment."""

from unittest.mock import patch

import numpy as np
import pytest

from mediagen import build_disk
from test_drive import nop_rom
from test_media import GEOM, SAMPLE, _flux_tracks
from vagrant_moses import drive, machine, media
from vagrant_moses.images import SCP, disks, write_scp, write_stream


@pytest.mark.parametrize("kind", ["scp", "kryoflux", "g64", "p64", "d81"])
def test_list_then_mount(kind):
    model = disks.DRIVE_MODELS[kind]
    data, _ = build_disk(GEOM["d81" if kind == "d81" else "d64"], SAMPLE)
    original = disks.load(bytes(data))
    if kind == "scp":
        source = write_scp(SCP(_flux_tracks(original)))
    elif kind == "kryoflux":
        source = {
            f"t{t//2:02d}.0.raw": write_stream(f)
            for t, f in _flux_tracks(original).items()
        }
    else:
        source = original.to_image(kind)
    with patch.object(disks, "to_disk", wraps=disks.to_disk) as decode:
        disk = disks.load(source)
        assert dict(media.iter_prgs("disk", disk)) == {
            f"disk/{name}": prg for name, prg, t in SAMPLE if t & 15 == 2
        }
        image = dict(media.iter_prgs("disk", disk, disks=False))["disk"]
        assert media.read_disk(image) == media.read_disk(bytes(data))
        m = machine.Machine(backend="native")
        m.attach_drive(8, model, disk, rom=nop_rom(model))
        mounted = drive.disk_of(m)
        assert mounted.tracks.keys() == disk.tracks.keys()
        for key, track in disk.tracks.items():
            if kind == "d81":
                np.testing.assert_array_equal(mounted.tracks[key].data, track.data)
            else:
                np.testing.assert_array_equal(mounted.tracks[key].cells, track.cells)
        decode.assert_called_once()
