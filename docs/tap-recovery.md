# Repairing damaged recordings

```bash
pip install "vagrant-moses[audio]"
vagrant-moses tape convert --repair side-a.wav
```

```python
from vagrant_moses import tapeaudio, taperecover

pulses, repairs = taperecover.recover(samples, rate)     # mono samples
image = tapeaudio.to_tap(pulses)
```

A zero crossing lost in a dropout, or added by noise, shifts every later bit of a program.
`taperecover` instead decides a program's pulses together, by what its loader can write.

1. The recording is read as [tapeaudio](tap-files.md#recordings) reads it. Programs and
   KERNAL blocks whose checksums pass are not searched.
2. Each loader's model searches the rest. A model is a graph whose arcs are pulses: two for
   a turbo loader, and for the KERNAL its leader, byte marker, bits and parity.
3. Parts whose checksums now pass replace the measured pulses. A failed repair changes
   nothing.
4. What the loader reads of every verified program, repaired or not, is written at its own
   pulse widths, so rounding to TAP units cannot misread it. Everything else stays as
   measured.

**The search** is a Viterbi search over whole waves. A path scores each wave's correlation
with one sine of its length, less a penalty for its distance from the expected length. The
local level weights the correlation, so a dropout says little about which pulses it hid, but
the time it took still limits them. Each path follows the tape's speed from its own pulses,
and follows it less where the signal is weak.

**Loaders.** The models cover the KERNAL and the formats `fasttape` verifies. The loader need
not be named: a repair is kept only where that format's pilot, sync and checksum are found.

**Trusting a repair.** Each `Repair` gives its samples, model, pulses and how many of the
pulses were `guessed`, having almost no signal. The checksums are eight bits, so one wrong
repair in 256 would pass. Treat a repair with many guessed pulses as a candidate to compare
with another copy.

**Limits.** A Turbo Tape 250 program can verify while the padding between its header and data
is damaged. No checksum covers the padding, so it is not repaired, and a tool that reads it
may reject the program. Custom loaders without a model are not repaired. Stereo channels are averaged,
not aligned. Searching with every model takes about as long as the damaged audio plays.
