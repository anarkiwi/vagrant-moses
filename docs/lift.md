# The C64 host of deity-informant's lifter

deity-informant lifts generic 6502/6510 code; everything it needs to know about a C64 is
here, in `vagrant_moses.lift` (`pip install "vagrant-moses[lift]"`). Nothing in the package
imports it, so the machine model keeps no dependency on the lifter.

| Module | Provides |
| --- | --- |
| `lift.devices` | `MODEL`, the VIC-II, SID, CIAs and colour RAM as a `deity_informant.devices.Model` |
| `lift.machine` | `C64`, the machine description deity-informant's SMC scenario space is read off |
| `lift.oracle` | `MachineOracle`, the cycle-exact machine labelling SMC cells |
| `lift.host` | the machine as the lift's host: facts, records, call checks, PSID/RSID boot |
| `lift.frames` | `FrameHost`, interrupt-driven tunes recorded and checked frame by frame |
| `lift.witnesses` | the banking and interrupt witness programs |
| `lift.scenarios` | the C64's SMC witness corpus and expectation table |

## Devices

`MODEL` describes every I/O register the C64 maps at `$D000-$DFFF` in deity-informant's
device vocabulary: a latch reads back its last write through its mask and mirrors, a
write-only register and an undescribed address read any byte, a counter (`$D012`, the CIA
timers) recurs at every value, a status register is sensitive to its acknowledge, and
`$D41B` (voice 3's oscillator) follows its control register. `named(addr)` gives the
`Named` register the [register tables](regnames.md) name at a canonical address.
`cgen.translate_c64` passes `MODEL` as the lift's `devices`.

## Machine description

`C64` is a `deity_informant.smc.machines.Machine`: the CPU roles plus `kernal_vector`
(`$0314-$0319`), `bank_reg` (`$00/$01`) and `reu_reg` (`$DF00-$DF1F`); the PLA windows
(`ram_under_rom`: BASIC and KERNAL, `ram_under_io`: `$D000-$DFFF`, `rom_vs_ram`: all
three); IRQ and NMI; the `$01` port; and the REU as a DMA device. `view(bits, addr)` is
what a fetch at `addr` reads under port bits `bits` (`"ram"`, `"rom"` or `"io"`).

## Oracle

`MachineOracle` runs calls on the native machine (`vagrant_moses._core.Machine`) from a
trapped sentinel (`SENTINEL`, `$CFF0`), follows interrupt entries and RTI as asynchronous
contexts and reads fetches through the live bank map, so banking, interrupt and port cells
are labelled with deity-informant's classifier. Two backends label a run: `python` (a
decode hook and `Classifier`) and `native` (the [SMC recorder](native.md), whose events
`native_cells` maps to the same cells). `core()` reports whether the native machine is
present.

## Host

| Function | Does |
| --- | --- |
| `bank_map(roms=None)` | the lift's bank map from the PLA, ROM-less or `real_roms()` |
| `boot(image, load, end, init, song, ntsc, kind, cia, roms)` | `Boot`: a tune's RAM, registers and driver I/O as sidplayfp leaves them for init |
| `machine_facts(image, calls, init, ports, max_cycles, roms)` | `awhbitahl.trace.Facts` of the calls as the machine runs them |
| `machine_session(...)` / `machine_record(...)` | the machine's init and call records: halt, registers, I/O log, RAM |
| `check(prog, image, reg, records, port, max_cycles, accs, ret)` | the first difference of a lift's calls from the records (`mismatch`), else None |
| `lift_check(image, entry, fact_calls, calls, init, ports, max_cycles, roms)` | `LiftCheck`: facts, lift and its check in one |
| `outcome(bad)` | `exact`, `halted` or `mismatch` of a check |

`FrameHost` records an interrupt-driven song's video frames: each frame's entry state, the
interrupts nested in it and its device log; `frames.lift` lifts them and `frames.check`
checks the lift frame by frame.

## Scenarios

`scenarios.build()` is deity-informant's synthesized, targeted and fuzzed CPU programs
plus the C64 witnesses (`witnesses()`: RAM under ROM and I/O fetched through another
configuration, a CIA-timer IRQ whose handler patches code and vectors), each labelled by an
oracle and classified by lifting it (machine programs through `host.lift_check`), then the
expectation table over every feasible cell of `C64`. `tests/data/smc_c64_corpus.json` and
`tests/data/smc_c64_expect.json` are what it writes:

```bash
python tools/smcgen.py [--fuzz N] [--seed S] [--out-dir DIR]
```

`tests/test_smc_scenarios.py` checks the table against the space, each witnessed cell's
corpus program, the witnesses' reproduction and a strict-xfail per cell that does not yet
lift exactly.

## Tools

The tools read tunes with pysidtracker (`tools/tunes.py`) and boot them with `host.boot`.

| Tool | Does |
| --- | --- |
| `bdiff.py PATH SONG` | a banked song's lift against the machine at its first mismatching call |
| `mtrace.py PATH SONG CALL` | the first instruction where the reference departs from the machine |
| `framediff.py ROOT PATH` | the first lifted interrupt frame that differs from the machine's |
| `traceequiv.py ROWS --hvsc ROOT` | the native trace and scan against the Python decode hooks |
| `smcequiv.py --corpus` | the oracle's native recorder against its Python classifier |
| `wpbank.py --rows ROWS` | bank-aware lifts of the tunes needing banking against the machine |
| `cgendump.py OUT` | the C of `tests/test_cgen.py`'s programs, to diff two versions |

`ROWS` is JSON lines of `path`, `kind` and the `cells` an oracle labelled the tune with.
