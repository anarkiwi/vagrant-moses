//! A 1541 as a peer of the C64 on the serial bus.

use moses_core::bus::{Bus, Peer, Until};
use moses_core::drive::{Drive, DriveModel};
use moses_core::machine::{BRK_LAYOUT, F, R, W};
use moses_core::wp::Stop;
use moses_core::{Config, Core, Host, Layout, SidDev};

struct Quiet;

impl Host for Quiet {
    fn sid_read(&mut self, _dev: usize, _cycle: i64, _reg: u8) -> u8 {
        0
    }
    fn sid_write(&mut self, _dev: usize, _cycle: i64, _reg: u8, _value: u8) {}
    fn event(&mut self, _cycle: i64, _name: u8) {}
    fn trap(&mut self, _core: &mut Core) -> bool {
        false
    }
    fn decode(&mut self, _core: &mut Core) {}
    fn port_write(&mut self, _core: &mut Core) {}
}

fn layouts() -> Vec<Layout> {
    let mut table = vec![Layout::default(); BRK_LAYOUT];
    let ops: [(usize, &[u8], i32); 4] = [
        (0xA9, &[R, F], 1),
        (0x8D, &[R, R, W, F], 2),
        (0x4C, &[R, R, F], 2),
        (0xAD, &[R, R, R, F], 3),
    ];
    for (op, ents, exec_at) in ops {
        table[op] = Layout {
            ents: ents.to_vec(),
            exec_at,
            rmw: false,
            mode: 0,
            base: (op as i32) << 3,
            branch: None,
        };
    }
    table
}

/// Release ATN, sample `$DD00` into `$2000+i` `n` times, assert ATN at the 16th.
fn c64(n: u16) -> Core {
    let mut p = vec![0xA9, 0x38, 0x8D, 0x02, 0xDD];
    for i in 0..n {
        if i == 16 {
            p.extend([0xA9, 0x08, 0x8D, 0x00, 0xDD]);
        }
        p.extend([0xAD, 0x00, 0xDD, 0x8D, i as u8, 0x20]);
    }
    let end = 0x1000 + p.len() as u16;
    p.extend([0x4C, end as u8, (end >> 8) as u8]);
    let mut ram = Box::new([0u8; 0x10000]);
    ram[0x1000..0x1000 + p.len()].copy_from_slice(&p);
    let mut kernal = Box::new([0u8; 0x10000]);
    kernal[0xFFFC] = 0x00;
    kernal[0xFFFD] = 0x10;
    kernal[0xFFFE] = 0x00;
    kernal[0xFFFF] = 0x10;
    let zero = || Box::new([0u8; 0x10000]);
    let mut core = Core::new(Config {
        ntsc: false,
        cia_new: false,
        ram,
        roms: [zero(), zero(), kernal],
        layouts: layouts(),
        sids: vec![(0xD400, SidDev::Host(0))],
        custom_sink: false,
        lines: 312,
        cycles_per_line: 63,
        reu: None,
    });
    core.reset(&mut Quiet, 0x1000, 100);
    core
}

/// A drive ROM that releases the bus, follows ATN through the C64's power-on hold (its
/// port's inputs), the release and the next assertion, then holds DATA from PB1 with
/// ATNA (PB4) following ATN; the acknowledge gate holds DATA from ATN's edge until then.
fn rom() -> Vec<u8> {
    let mut rom = vec![0xEAu8; 0x4000];
    let code = [
        0xA9, 0x1A, 0x8D, 0x02, 0x18, // LDA #$1A ; STA $1802
        0xA9, 0x00, 0x8D, 0x00, 0x18, // LDA #$00 ; STA $1800
        0xAD, 0x00, 0x18, 0x10, 0xFB, // LDA $1800 ; BPL
        0xAD, 0x00, 0x18, 0x30, 0xFB, // LDA $1800 ; BMI
        0xAD, 0x00, 0x18, 0x10, 0xFB, // LDA $1800 ; BPL
        0xA9, 0x12, 0x8D, 0x00, 0x18, // LDA #$12 ; STA $1800
        0x4C, 0x1E, 0xC0, // JMP *
    ];
    rom[..code.len()].copy_from_slice(&code);
    rom[0x3FFC..].copy_from_slice(&[0x00, 0xC0, 0x00, 0xC0]);
    rom
}

/// The C64's samples of `$DD00` and the cycles each side reached, run in `steps`.
fn run(quantum: u64, steps: &[i64]) -> (Vec<u8>, i64, u64, Vec<u8>) {
    let mut core = c64(48);
    let drive = Drive::new(DriveModel::D1541, &rom(), 8, None).unwrap();
    assert_eq!(drive.clocks(), vec![1_000_000]);
    let mut bus = Bus::new(985_248, vec![Box::new(drive)], quantum).unwrap();
    let mut h = Quiet;
    let mut limit = core.t;
    for &n in steps {
        limit += n;
        bus.run(&mut core, &mut h, limit);
    }
    let samples = core.s.ram[0x2000..0x2030].to_vec();
    let mut lag = bus.peers[0].core(1);
    let mut state = Vec::new();
    lag.save(&mut state);
    (samples, core.start(), lag.cycles(), state)
}

#[test]
fn the_drive_answers_atn_on_data_and_the_c64_sees_it() {
    let (samples, start, drive, _) = run(19_656, &[2_000]);
    let first = 1 + samples[1..].iter().position(|v| v & 0x80 == 0).unwrap();
    assert!(
        samples[..16].iter().all(|v| v & 0x80 != 0),
        "{samples:02x?}"
    );
    assert!((16..18).contains(&first), "{samples:02x?}");
    assert!(samples[first..].iter().all(|v| v & 0x80 == 0));
    assert!(drive as f64 >= (start as f64) * 1e6 / 985_248.0 - 8.0);
}

#[test]
fn catching_up_every_cycle_or_every_frame_gives_one_timeline() {
    let base = run(1, &[2_000]);
    assert_eq!(run(19_656, &[2_000]), base);
    assert_eq!(run(7, &[300, 1, 699, 1_000]), base);
    assert_eq!(run(19_656, &[6, 4, 8, 129, 2_000]).0, base.0);
}

#[test]
fn run_until_stops_both_sides_at_the_first_change() {
    let mut core = c64(48);
    let drive = Drive::new(DriveModel::D1541, &rom(), 8, None).unwrap();
    let mut bus = Bus::new(985_248, vec![Box::new(drive)], 19_656).unwrap();
    let mut h = Quiet;
    let limit = core.t + 50_000;
    let mut seen = Vec::new();
    while bus.run_until(&mut core, &mut h, 1 << 2, limit) == Until::Changed {
        let lag = bus.peers[0].core(1).cycles() as f64;
        let at = core.start() as f64 * 1e6 / 985_248.0;
        assert!(lag <= at + 8.0, "{lag} {at}");
        seen.push((core.start(), bus.low(&core) & 1 << 2));
    }
    assert!(seen.len() >= 2, "{seen:?}");
    assert!(seen.windows(2).all(|w| w[0].1 != w[1].1), "{seen:?}");
    assert_eq!(seen.last().unwrap().1, 1 << 2);
    let stop = seen.last().unwrap().0;
    assert!(stop < limit - 40_000, "{stop}");
    let (base, ..) = run(19_656, &[2_000]);
    let limit = core.t + 1_000;
    assert_eq!(
        bus.run_until(&mut core, &mut h, 1 << 1, limit),
        Until::Limit
    );
    assert!(core.start() >= limit);
    assert_eq!(core.s.ram[0x2000..0x2030], base[..]);
}

#[test]
fn the_1571_lists_its_two_clocks() {
    let d = Drive::new(DriveModel::D1571, &[0xEA; 0x8000], 8, None).unwrap();
    assert_eq!(d.clocks(), vec![1_000_000, 2_000_000]);
}

/// C64 and drive cycles per second with a 1541 running the DOS ROM at `$MOSES_DOS1541`
/// (`cargo test --release --test drive_bus -- --ignored --nocapture`).
#[test]
#[ignore]
fn c64_and_1541_dos_speed() {
    let Ok(path) = std::env::var("MOSES_DOS1541") else {
        return;
    };
    let rom = std::fs::read(path).unwrap();
    let mut core = c64(48);
    let drive = Drive::new(DriveModel::D1541, &rom, 8, None).unwrap();
    let mut bus = Bus::new(985_248, vec![Box::new(drive)], 19_656).unwrap();
    let mut h = Quiet;
    let (start, t0) = (core.t, std::time::Instant::now());
    for frame in 1..=200 {
        bus.run(&mut core, &mut h, start + frame * 19_656);
    }
    let secs = t0.elapsed().as_secs_f64();
    let c64 = (core.t - start) as f64;
    let drive = bus.peers[0].core(1).cycles() as f64;
    println!(
        "C64 {:.0} cycles/s, drive {:.0} cycles/s, combined {:.0} cycles/s",
        c64 / secs,
        drive / secs,
        (c64 + drive) / secs
    );
}

/// A 1571 ROM that waits, shifts `$A5` out of its 6526, SRQ clocking each bit, then idles.
fn shifter() -> Vec<u8> {
    let mut rom = vec![0xEAu8; 0x8000];
    let code = [
        0xA2, 0x00, 0xCA, 0xD0, 0xFD, // LDX #0 ; DEX ; BNE
        0xA9, 0x02, 0x8D, 0x03, 0x18, // LDA #$02 ; STA $1803
        0x8D, 0x01, 0x18, // STA $1801: FSDIR out
        0xA9, 0x01, 0x8D, 0x04, 0x40, // LDA #$01 ; STA $4004
        0xA9, 0x00, 0x8D, 0x05, 0x40, // LDA #$00 ; STA $4005
        0xA9, 0x51, 0x8D, 0x0E, 0x40, // LDA #$51 ; STA $400E
        0xA9, 0xA5, 0x8D, 0x0C, 0x40, // LDA #$A5 ; STA $400C
        0x4C, 0x21, 0xC0, // JMP *
    ];
    rom[0x4000..0x4000 + code.len()].copy_from_slice(&code);
    rom[0x7FFC..].copy_from_slice(&[0x00, 0xC0, 0x00, 0xC0]);
    rom
}

/// A C64 that waits, then reads CIA 1's ICR into `$2000`.
fn flag_reader() -> Core {
    let mut core = c64(0);
    let mut p = Vec::new();
    for _ in 0..3_000 {
        p.extend([0xA9, 0x00]);
    }
    p.extend([0xAD, 0x0D, 0xDC, 0x8D, 0x00, 0x20]);
    let end = 0x3000 + p.len() as u16;
    p.extend([0x4C, end as u8, (end >> 8) as u8]);
    core.s.ram[0x3000..0x3000 + p.len()].copy_from_slice(&p);
    core.reset(&mut Quiet, 0x3000, 100);
    core
}

#[test]
fn srq_pulses_between_icr_reads_set_flag() {
    let mut core = flag_reader();
    let drive = Drive::new(DriveModel::D1571, &shifter(), 8, None).unwrap();
    let mut bus = Bus::new(985_248, vec![Box::new(drive)], 19_656).unwrap();
    let limit = core.t + 8_000;
    bus.run(&mut core, &mut Quiet, limit);
    assert_eq!(core.s.ram[0x2000] & 0x10, 0x10);
}

#[test]
fn run_until_stops_every_drive_at_the_change() {
    let mut core = c64(48);
    let idle = Drive::new(DriveModel::D1571, &idler(), 9, None).unwrap();
    let drive = Drive::new(DriveModel::D1541, &rom(), 8, None).unwrap();
    let peers: Vec<Box<dyn Peer>> = vec![Box::new(drive), Box::new(idle)];
    let mut bus = Bus::with_rise(985_248, peers, 19_656, 0.5).unwrap();
    assert_eq!(bus.rise_us(), 0.5);
    let limit = core.t + 50_000;
    assert_eq!(
        bus.run_until(&mut core, &mut Quiet, 1 << 2, limit),
        Until::Changed
    );
    let at = core.start() as f64 * 1e6 / 985_248.0;
    for (i, p) in bus.peers.iter_mut().enumerate() {
        let lag = p.core(i as u32 + 1).cycles() as f64;
        assert!((lag - at).abs() <= 8.0, "{lag} {at}");
    }
    bus.set_rise(0.0);
    assert!(Bus::new(985_248, (0..5).map(|_| idle_peer()).collect(), 1).is_err());
}

/// A 1571 ROM that releases the bus and idles.
fn idler() -> Vec<u8> {
    let mut idle = vec![0xEAu8; 0x8000];
    let code = [
        0xA9, 0x1A, 0x8D, 0x02, 0x18, 0xA9, 0x00, 0x8D, 0x00, 0x18, 0x4C, 0x0A, 0xC0,
    ];
    idle[0x4000..0x4000 + code.len()].copy_from_slice(&code);
    idle[0x7FFC..].copy_from_slice(&[0x00, 0xC0, 0x00, 0xC0]);
    idle
}

fn idle_peer() -> Box<dyn Peer> {
    Box::new(Drive::new(DriveModel::D1541, &rom(), 8, None).unwrap())
}

/// A C64 that samples the bus into `$2000+` as [`c64`] does, then toggles ATN forever.
fn toggler() -> Core {
    let mut core = c64(16);
    let mut p = Vec::new();
    for i in 0..16u8 {
        p.extend([
            0xA9,
            0x08,
            0x8D,
            0x00,
            0xDD,
            0xAD,
            0x00,
            0xDD,
            0x8D,
            0x10 + i,
            0x20,
        ]);
        p.extend([0xA9, 0x00, 0x8D, 0x00, 0xDD]);
    }
    p.extend([0x4C, 0x00, 0x30]);
    core.s.ram[0x3000..0x3000 + p.len()].copy_from_slice(&p);
    let tail = core.s.ram[0x1000..0x2000]
        .windows(3)
        .rposition(|w| w[0] == 0x4C)
        .unwrap();
    core.s.ram[0x1000 + tail + 1..0x1000 + tail + 3].copy_from_slice(&[0x00, 0x30]);
    core
}

/// The C64 toggling ATN with a 1541 answering it and an idle 1571 beside them.
fn pair() -> (Core, Bus) {
    let answers = Drive::new(DriveModel::D1541, &rom(), 8, None).unwrap();
    let idle = Drive::new(DriveModel::D1571, &idler(), 9, None).unwrap();
    let peers: Vec<Box<dyn Peer>> = vec![Box::new(answers), Box::new(idle)];
    (
        toggler(),
        Bus::with_rise(985_248, peers, 19_656, 0.25).unwrap(),
    )
}

fn digest(core: &Core, bus: &mut Bus) -> u128 {
    moses_core::digest::digest(core, Some(bus))
}

/// What a run leaves: the C64's samples, its cycle, the digest and each drive's state.
fn ends(core: &Core, bus: &mut Bus) -> (Vec<u8>, i64, u128, Vec<Vec<u8>>) {
    let drives = (0..bus.peers.len())
        .map(|i| {
            let mut state = Vec::new();
            bus.peers[i].core(i as u32 + 1).save(&mut state);
            state
        })
        .collect();
    let samples = core.s.ram[0x2000..0x2030].to_vec();
    (samples, core.start(), digest(core, bus), drives)
}

fn drive(bus: &mut Bus, i: usize) -> &mut Drive {
    bus.peers[i].as_any().downcast_mut().unwrap()
}

#[test]
fn a_forked_bus_runs_as_one_never_forked_and_apart_from_its_original() {
    let (mut core, mut bus) = pair();
    let t0 = core.t;
    for n in [700, 2_000, 42_000] {
        bus.run(&mut core, &mut Quiet, t0 + n);
    }
    let reference = ends(&core, &mut bus);
    let (mut core, mut bus) = pair();
    bus.run(&mut core, &mut Quiet, t0 + 700);
    let at = digest(&core, &mut bus);
    let (mut fc, mut fb) = (core.fork().unwrap(), bus.fork().unwrap());
    assert_eq!(digest(&fc, &mut fb), at);
    for n in [701, 1_500, 9_000, 25_000, 41_000, 42_000] {
        fb.run(&mut fc, &mut Quiet, t0 + n);
    }
    assert_eq!(digest(&core, &mut bus), at);
    assert_eq!(ends(&fc, &mut fb), reference);
    let (mut gc, mut gb) = (fc.fork().unwrap(), fb.fork().unwrap());
    gb.run(&mut gc, &mut Quiet, t0 + 43_000);
    assert_eq!(ends(&fc, &mut fb), reference);
    for n in [2_000, 42_000] {
        bus.run(&mut core, &mut Quiet, t0 + n);
    }
    assert_eq!(ends(&core, &mut bus), reference);
}

#[test]
fn the_digest_sees_each_drive_and_a_pending_line_change() {
    let (mut core, mut bus) = pair();
    let limit = core.t + 1_000;
    bus.run(&mut core, &mut Quiet, limit);
    let base = digest(&core, &mut bus);
    assert_ne!(base, moses_core::digest::digest(&core, None));
    let mut f = bus.fork().unwrap();
    assert_eq!(digest(&core, &mut f), base);
    drive(&mut f, 0).cpu_mut().x ^= 1;
    assert_ne!(digest(&core, &mut f), base);
    let mut f = bus.fork().unwrap();
    let d = drive(&mut f, 1);
    d.poke(0x0400, d.peek(0x0400) ^ 1);
    assert_ne!(digest(&core, &mut f), base);
    let mut f = bus.fork().unwrap();
    f.wires()
        .drive(0, moses_core::iec::CLK, true, core.t as u64 + 50);
    assert_ne!(digest(&core, &mut f), base);
    let mut f = bus.fork().unwrap();
    f.set_rise(1.0);
    assert_ne!(digest(&core, &mut f), base);
}

#[test]
fn runs_split_apart_digest_equal_though_their_wires_kept_other_history() {
    let mut ends = Vec::new();
    for steps in [&[2_000i64, 42_000][..], &[9_000, 25_000, 41_000, 42_000]] {
        let (mut core, mut bus) = pair();
        let t0 = core.t;
        for &n in steps {
            bus.run(&mut core, &mut Quiet, t0 + n);
        }
        ends.push((bus.wires().save(), digest(&core, &mut bus)));
    }
    assert_ne!(ends[0].0, ends[1].0);
    assert_eq!(ends[0].1, ends[1].1);
}

/// The drive's stop of the run just ended, the cycle its CPU stands at, and the C64's next
/// instruction start and the 1571's cycle.
fn stopped(core: &Core, bus: &mut Bus) -> Option<(Stop, u64, i64, u64)> {
    let idle = drive(bus, 1).cpu().cycles;
    let d = drive(bus, 0);
    let s = d.last_stop.clone()?;
    Some((s, d.cpu().cycles, core.start(), idle))
}

#[test]
fn a_drive_stop_ends_the_run_at_one_moment_of_the_bus() {
    let (mut core, mut bus) = pair();
    let breaks = [0xC00A, 0xC00F, 0xC014, 0xC01E];
    let reset = core.start() as i128 * 1_000_000;
    for pc in breaks {
        drive(&mut bus, 0).wp_mut().add_break(pc);
    }
    let mut seen = Vec::new();
    while seen.len() < 200 {
        let limit = core.t + 40_000;
        bus.run(&mut core, &mut Quiet, limit);
        let (s, at, c64, idle) = stopped(&core, &mut bus).expect("a stop");
        let Stop::Break { pc, cycle } = s else {
            panic!("{s:?}");
        };
        assert!(breaks.contains(&pc) && drive(&mut bus, 0).cpu().pc == pc);
        assert_eq!(cycle as u64, at);
        let (tau, s) = (at as i128 * 985_248, c64 as i128 * 1_000_000);
        if tau < reset {
            assert_eq!(
                c64, 100,
                "a drive catching up stops with the C64 where it stands"
            );
        } else {
            assert!(s - 4 * 1_000_000 <= tau && tau < s, "{at} {c64}");
        }
        assert!(at <= idle && idle < at + 4, "{at} {idle}");
        assert!(core.start() < limit);
        seen.push(pc);
    }
    assert!(breaks.iter().all(|pc| seen.contains(pc)), "{seen:x?}");
}

#[test]
fn stops_set_and_never_met_change_nothing_and_a_fork_replays_them() {
    let (mut core, mut bus) = pair();
    let t0 = core.t;
    bus.run(&mut core, &mut Quiet, t0 + 30_000);
    let reference = ends(&core, &mut bus);
    let (mut core, mut bus) = pair();
    drive(&mut bus, 1).wp_mut().add_break(0x1234);
    let b = drive(&mut bus, 0).wp_mut().add_break(0xC01E);
    let mut stops = Vec::new();
    while core.start() < t0 + 20_000 - 1 {
        bus.run(&mut core, &mut Quiet, t0 + 20_000);
        if let Some(s) = stopped(&core, &mut bus) {
            stops.push(s);
        }
        if stops.len() == 10 {
            let (mut fc, mut fb) = (core.fork().unwrap(), bus.fork().unwrap());
            assert!(drive(&mut fb, 0).wp().is_none());
            drive(&mut fb, 0).wp_mut().add_break(0xC01E);
            let mut theirs = Vec::new();
            for _ in 0..20 {
                fb.run(&mut fc, &mut Quiet, t0 + 30_000);
                theirs.extend(stopped(&fc, &mut fb));
            }
            let mut ours = Vec::new();
            let (mut oc, mut ob) = (core.fork().unwrap(), bus.fork().unwrap());
            drive(&mut ob, 0).wp_mut().add_break(0xC01E);
            for _ in 0..20 {
                ob.run(&mut oc, &mut Quiet, t0 + 30_000);
                ours.extend(stopped(&oc, &mut ob));
            }
            assert_eq!(theirs, ours);
            assert_eq!(digest(&fc, &mut fb), digest(&oc, &mut ob));
        }
    }
    assert!(stops.len() > 100);
    assert!(drive(&mut bus, 0).wp_mut().remove_break(b));
    bus.run(&mut core, &mut Quiet, t0 + 30_000);
    assert_eq!(ends(&core, &mut bus), reference);
}

#[test]
fn run_until_reports_a_drive_stop() {
    let (mut core, mut bus) = pair();
    drive(&mut bus, 1).wp_mut().add_break(0xC00A);
    let limit = core.t + 40_000;
    let mask = 1 << moses_core::iec::DATA;
    assert_eq!(
        bus.run_until(&mut core, &mut Quiet, mask, limit),
        Until::Stopped
    );
    let d = drive(&mut bus, 1);
    assert_eq!(d.cpu().pc, 0xC00A);
    assert!(matches!(d.last_stop, Some(Stop::Break { pc: 0xC00A, .. })));
    assert!(drive(&mut bus, 0).last_stop.is_none());
}
