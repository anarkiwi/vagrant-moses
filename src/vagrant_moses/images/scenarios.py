"""Whole-track scenarios of surveyed tracks (:mod:`.survey` rows), judged against
clean-DOS outlier bounds (:func:`.diskmap.load_thresholds`).
"""

import numpy as np

from .cycle import TrackKind
from .gcr import SECTORS_PER_ZONE, bits_per_revolution
from .image import SIDE1_TRACK_BASE
from .sector import GAP_BYTE, SectorError
from .survey import MAX_TRACK

MAJORITY = 0.5
LINEAR_KINDS = ("nib", "nbz", "nb2")
DOS_TRACKS = 35
_CYCLIC = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
ILLEGAL_FILL = np.zeros(257, bool)  # index -1 (no gap bytes) is False
ILLEGAL_FILL[:256] = (
    np.lib.stride_tricks.sliding_window_view(np.hstack((_CYCLIC, _CYCLIC[:, :2])), 3, 1)
    .sum(axis=2)
    .min(axis=1)
    == 0
)


def derive(tracks, fmt):
    """Per-track derived columns; ``fmt`` is the source format of each track."""
    t = tracks
    half = t["halftrack"].astype(np.int64)
    track = half // 2 + SIDE1_TRACK_BASE * t["side"]
    whole = half % 2 == 0
    std_n = np.where(
        whole & (half // 2 <= MAX_TRACK), np.array(SECTORS_PER_ZONE)[t["std_zone"]], 0
    )
    linear = np.isin(fmt, LINEAR_KINDS)
    formatted = t["kind"] == TrackKind.FORMATTED
    length = np.where(
        linear,
        np.where(t["hdr_period"] > 0, t["hdr_period"], np.nan),
        np.where(t["kind"] == TrackKind.KILLER, np.nan, t["rev_len"]),
    )
    n_ok = t["errors_cap"][:, SectorError.OK]
    nominal = np.array([bits_per_revolution(z) for z in range(4)])
    period_zone = np.argmin(
        np.abs(np.log(np.maximum(t["hdr_period"], 1)[:, None] / nominal)), axis=1
    )
    dos = whole & (t["n_hdr"] > 0) & (t["hdr_track"] == track)
    clean = (
        dos
        & formatted
        & (half // 2 <= DOS_TRACKS)
        & (t["zone"] == t["std_zone"])
        & (n_ok == std_n)
        & (t["n_sect"] == std_n)
        & (t["n_dupe"] == 0)
    )
    return {
        "track": track,
        "whole": whole,
        "std_n": std_n,
        "linear": linear,
        "formatted": formatted,
        "ratio": length / t["nominal"],
        "n_ok": n_ok,
        "dos": dos,
        "clean": clean,
        "period_zone": np.where(t["hdr_period"] > 0, period_zone, -1),
    }


def neighbour(tracks, offset, column):
    """``column`` of the track ``offset`` halftracks away on the same disk (nan if absent)."""
    ident = tracks["image"].astype(np.int64) * 512 + tracks["key"]
    order = np.argsort(ident, kind="stable")
    pos = np.searchsorted(ident[order], ident + offset)
    pos = np.minimum(pos, len(ident) - 1)
    found = ident[order][pos] == ident + offset
    return np.where(found, tracks[column][order][pos].astype(float), np.nan)


def scenarios(tracks, d, thr):
    """Boolean track masks per scenario (they overlap)."""
    t = tracks
    fam = {
        k: np.where(d["linear"], thr["linear"][k], thr["circular"][k])
        for k, v in thr["linear"].items()
        if np.isscalar(v)
    }
    whole, formatted, dos = d["whole"], d["formatted"], d["dos"]
    upper = (t["halftrack"] // 2 > DOS_TRACKS) & (t["side"] == 0)
    crosstalk = np.fmax(neighbour(t, -1, "sim_half"), t["sim_half"]) > fam["similar"]
    present = t["kind"] != TrackKind.UNFORMATTED
    noise = (t["kind"] == TrackKind.UNFORMATTED) & (t["n_hdr"] == 0)
    fill = present & ILLEGAL_FILL[t["gap_top"]] & (t["gap_top_frac"] > MAJORITY)
    lower = upper & (t["n_hdr"] > 0) & (t["hdr_track"] < d["track"])
    own = formatted & ~fill
    return {
        "standard_dos": d["clean"],
        "dos_with_errors": dos & ~upper & (d["n_ok"] < d["std_n"]),
        "extended_36_42": whole & upper & own & ~lower,
        "extended_dos_headers": whole & upper & dos,
        "extended_lower_copy": whole & lower,
        "half_track_data": ~whole & own & ~crosstalk,
        "half_track_crosstalk": ~whole & formatted & crosstalk,
        "fat_track": whole
        & own
        & (t["sim_next"] > fam["similar"])
        & (t["halftrack"] < 2 * DOS_TRACKS),
        "killer": t["kind"] == TrackKind.KILLER,
        "unformatted_1_35": ~upper & noise,
        "unformatted_36_42": upper & noise,
        "no_flux_fill": fill,
        "no_sync": own & (t["n_sync"] == 0),
        "long_sync": present & (t["sync_max"] > fam["sync_long"]),
        "short_sync": present & (t["n_sync"] > 0) & (t["sync_min"] < fam["sync_short"]),
        "extra_sectors": dos & (t["n_extra"] > 0),
        "custom_sectors": own & (t["n_sync"] > 0) & (t["n_hdr"] == 0),
        "nonstandard_density": whole & own & (t["zone"] != t["std_zone"]),
        "density_label_mismatch": (d["period_zone"] >= 0)
        & (d["period_zone"] != t["zone"]),
        "mixed_density": t["zones"] > 1,
        "long_track": own & (d["ratio"] > fam["ratio_long"]),
        "short_track": own & (d["ratio"] < fam["ratio_short"]),
        "weak_multipass": t["mp_disagree"] > fam["multipass"],
        "illegal_gcr": own & (t["bad_span"] > fam["bad_span"]),
        "duplicate_headers": t["n_dupe"] > 0,
        "id_mismatch": t["id_mis"] > 0,
        "header_track_mismatch": whole
        & ~upper
        & (t["n_hdr"] > 0)
        & (t["hdr_track"] != d["track"]),
        "nonstandard_data_mark": t["n_data_nonstd"] > 0,
        "nonstandard_gap_fill": dos & (t["gap_top"] != GAP_BYTE),
    }
