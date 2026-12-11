"""Synthetic SID tunes the lift tools' tests run (pysidtracker writes the files)."""

from pysidtracker.header import write_psid

# play stores $01 twice
BANKED = bytes.fromhex("60" "a9358501a9378501" "8d00d460")
# a KERNAL-path IRQ handler beside a main context counting in $0150/$0151
BUSY = bytes.fromhex(
    "78a9358501a9308dfeffa9108dffff58" "ee5001d0fbee5101ad5101c940d0f1" "8d20d04c1010"
).ljust(0x30, b"\xea") + bytes.fromhex("ad0ddc40")


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def sid(
    code, play, init=0x1000, magic=b"PSID", songs=1, speed=0, flags=0x14, load=0x1000
):
    """A tune file of ``code`` loaded at ``load``."""
    return write_psid(
        kind=magic.decode(),
        load=load,
        init=init,
        play=play,
        image=code,
        songs=songs,
        speed=speed,
        flags=flags,
    )
