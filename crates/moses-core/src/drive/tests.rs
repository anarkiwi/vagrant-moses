use super::standalone::Standalone;
use super::*;
use crate::wp::{Hit, Watchpoint};

/// A ROM of NOPs with `code` at its start (`$C000`), `irq` at `$C100` and the vectors.
fn rom(model: DriveModel, code: &[u8], irq: &[u8]) -> Vec<u8> {
    let size = model.rom_size();
    let mut r = vec![0xEA; size];
    let base = size - 0x4000;
    r[base..base + code.len()].copy_from_slice(code);
    r[base + 0x100..base + 0x100 + irq.len()].copy_from_slice(irq);
    r[size - 4..].copy_from_slice(&[0x00, 0xC0, 0x00, 0xC1]);
    r
}

fn drive(model: DriveModel, code: &[u8], irq: &[u8], disk: Option<Disk>) -> Drive {
    Drive::new(model, &rom(model, code, irq), 8, disk).expect("a drive")
}

fn bits(bytes: &[u8]) -> Vec<u8> {
    bytes
        .iter()
        .flat_map(|b| (0..8).rev().map(move |i| b >> i & 1))
        .collect()
}

const DATA16: [u8; 16] = [
    0x52, 0x57, 0x29, 0x4A, 0x55, 0x5A, 0x6B, 0x75, 0xA5, 0xB5, 0x96, 0x69, 0x4B, 0xD6, 0x5B, 0x6D,
];

fn gcr_disk() -> Disk {
    let mut bytes = vec![0x55; 20];
    bytes.extend([0xFF; 5]);
    bytes.extend(DATA16);
    bytes.resize(61538 / 8, 0x55);
    Disk {
        tracks: vec![(
            (0, 36),
            Track {
                cells: bits(&bytes),
                weak: Vec::new(),
            },
        )],
        ..Disk::default()
    }
}

/// Motor on, wait for SYNC, then sixteen bytes by `BVC *` into `$0400`.
const READ16: [u8; 28] = [
    0xA9, 0x04, 0x8D, 0x00, 0x1C, 0x2C, 0x00, 0x1C, 0x30, 0xFB, 0xB8, 0xA2, 0x00, 0x50, 0xFE, 0xB8,
    0xAD, 0x01, 0x1C, 0x9D, 0x00, 0x04, 0xE8, 0xE0, 0x10, 0xD0, 0xF2, 0x60,
];

fn read16_drive() -> Drive {
    let mut d = drive(
        DriveModel::D1541,
        &[0x4C, 0x00, 0xC0],
        &[],
        Some(gcr_disk()),
    );
    d.poke(0x1C0C, 0xEE);
    d.poke(0x1C02, 0x6F);
    d.poke(0x1C00, 0x00);
    d.set_halftrack(36);
    for (i, &b) in READ16.iter().enumerate() {
        d.poke(0x300 + i as u16, b);
    }
    d.call(0x300);
    d
}

#[test]
fn memory_map_and_reset_vector() {
    let mut d = drive(DriveModel::D1541, &[0x4C, 0x00, 0xC0], &[], None);
    assert_eq!(d.cpu().pc, 0xC000);
    assert_eq!(d.peek(0x8000), 0x4C);
    assert_eq!(d.peek(0xC001), 0x00);
    d.poke(0x0010, 7);
    assert_eq!(d.peek(0x2010), 7);
    d.poke(0x6011, 9);
    assert_eq!(d.peek(0x0011), 9);
    assert_eq!(d.peek(0x0900), 0);
    d.poke(0x3802, 0x1A);
    assert_eq!(d.peek(0x1802), 0x1A);
    assert_eq!(d.peek(0x1800) & 0x60, 0);
    assert!(Drive::new(DriveModel::D1541, &[0; 10], 8, None).is_err());
    assert!(Drive::new(
        DriveModel::D1541,
        &rom(DriveModel::D1541, &[], &[]),
        12,
        None
    )
    .is_err());
    let r = rom(DriveModel::D1541, &[], &[]);
    let e = Drive::with_expansion(DriveModel::D1541, &r, 9, None, &[(0x8000, 0xA000)])
        .expect("expansion");
    e.mem().set_ram(0x8000, 0x77);
    assert_eq!(e.peek(0x8000), 0x77);
    assert_eq!(e.peek(0xA000), 0xEA);
    assert_eq!(e.peek(0x1800) & 0x60, 0x20);
    assert!(Drive::with_expansion(DriveModel::D1541, &r, 9, None, &[(0x8800, 0xA000)]).is_err());
    let mut f = drive(DriveModel::D1571, &[], &[], None);
    assert_eq!(f.peek(0x4567), f.peek(0x4007));
    assert_eq!(f.peek(0x1000), 0);
    f.poke(0x7FF2, 0x5A);
    assert_eq!((f.peek(0x4002), f.peek(0x6122)), (0x5A, 0x5A));
    assert_eq!(f.peek(0x2000) & 1, 0);
    assert_eq!(f.peek(0x8000), 0xEA);
}

#[test]
fn bvc_loop_reads_gcr_bytes_after_sync() {
    let mut d = read16_drive();
    d.run_to(400_000);
    assert!(d.halted());
    let got: Vec<u8> = (0..16).map(|i| d.peek(0x400 + i)).collect();
    assert_eq!(got, DATA16);
}

#[test]
fn save_load_replays_exactly() {
    let mut d = read16_drive();
    d.run_to(50_000);
    let mid = d.save();
    d.run_to(300_000);
    let end = d.save();
    let mut e = read16_drive();
    e.load(&mid).expect("load");
    assert_eq!(e.save(), mid);
    e.run_to(300_000);
    assert_eq!(e.save(), end);
    assert!(e.load(&mid[..20]).is_err());
}

const ATN_SETUP: [u8; 23] = [
    0x78, 0xA9, 0x1A, 0x8D, 0x02, 0x18, 0xA9, 0x00, 0x8D, 0x00, 0x18, 0xA9, 0x01, 0x8D, 0x0C, 0x18,
    0xA9, 0x82, 0x8D, 0x0E, 0x18, 0x58, 0x4C,
];

#[test]
fn atn_raises_the_ca1_irq_and_the_acknowledge_holds_data() {
    let mut code = ATN_SETUP.to_vec();
    code.extend([0x16, 0xC0]);
    let irq = [0xE6, 0x10, 0xAD, 0x01, 0x18, 0x40];
    let mut s = Standalone::new(drive(DriveModel::D1541, &code, &irq, None));
    s.set_trace(0, true);
    s.run(200);
    assert_eq!(s.bus_low(s.now()), 0);
    s.set_line(ATN, true, None);
    s.run(200);
    assert_eq!(s.drives[0].peek(0x10), 1);
    assert_eq!(s.bus_low(s.now()), 1 << ATN | 1 << DATA);
    s.set_line(ATN, false, None);
    s.run(200);
    assert_eq!(s.bus_low(s.now()), 0);
    assert_eq!(s.drives[0].peek(0x10), 1);
    let t = s.take_trace(0);
    assert!(t.inst.len() > 100 * INST_BYTES);
    let masks: Vec<u8> = t.lines.chunks(LINE_BYTES).map(|r| r[8]).collect();
    assert!(masks.contains(&(1 << ATN | 1 << DATA)));
    let mid = s.save();
    s.run(500);
    let after = s.save();
    s.load(&mid).expect("load");
    s.run(500);
    assert_eq!(s.save(), after);
}

/// Port B's outputs low (FSDIR in, the bus released), timer A off, then wait for the serial port's flag and keep
/// the byte in `$10`.
const SERIAL_IN: [u8; 28] = [
    0xA9, 0x3A, 0x8D, 0x03, 0x40, 0xA9, 0x00, 0x8D, 0x01, 0x40, 0x8D, 0x0E, 0x40, 0xAD, 0x0D, 0x40,
    0x29, 0x08, 0xF0, 0xF9, 0xAD, 0x0C, 0x40, 0x85, 0x10, 0x4C, 0x19, 0xC0,
];

fn mfm_drive(code: &[u8]) -> Drive {
    let m = DriveModel::D1581;
    let disk = MfmDisk {
        tracks: vec![((0, 1), (vec![0x4E; 6250], vec![0; 6250]))],
        ..MfmDisk::default()
    };
    Drive::with_media(
        m,
        &rom(m, code, &[]),
        9,
        None,
        Some(disk),
        WdConfig::default(),
        &[],
    )
    .expect("a 1581")
}

#[test]
fn the_1581_map_ports_and_disk_change() {
    let mut d = mfm_drive(&[0x4C, 0x00, 0xC0]);
    assert_eq!(d.hz(), HZ2);
    d.poke(0x1FFF, 0x5A);
    assert_eq!(d.peek(0x1FFF), 0x5A);
    assert_eq!(d.peek(0x2345), 0x23);
    assert_eq!(d.peek(0x8000), 0xEA);
    let pa = d.peek(0x4000);
    assert_eq!(pa & 0x18, 1 << 3);
    assert_eq!(pa & 0x80, 0);
    d.poke(0x6001, 7);
    assert_eq!(d.peek(0x6001), 7);
    assert!(d.mfm_disk().is_some());
    d.insert(None, false).expect("eject");
    assert!(d.mfm_disk().is_none());
    let mut g = drive(DriveModel::D1541, &[], &[], None);
    assert!(g.insert(None, true).is_err());
    let r = rom(DriveModel::D1541, &[], &[]);
    let m = Some(MfmDisk::default());
    assert!(
        Drive::with_media(DriveModel::D1541, &r, 8, None, m, WdConfig::default(), &[]).is_err()
    );
}

#[test]
fn host_srq_rises_clock_data_into_the_1581_cia() {
    let mut s = Standalone::new(mfm_drive(&SERIAL_IN));
    assert_eq!(s.drives[0].hz(), HZ2);
    s.run(100);
    for i in (0..8).rev() {
        s.set_line(DATA, 0xA5 >> i & 1 == 0, None);
        s.set_line(SRQ, true, None);
        s.run(20);
        s.set_line(SRQ, false, None);
        s.run(20);
    }
    s.set_line(DATA, false, None);
    s.run(100);
    assert_eq!(s.drives[0].peek(0x10), 0xA5);
}

#[test]
fn run_until_stops_after_the_change_or_at_the_limit() {
    let mut code = ATN_SETUP.to_vec();
    code.extend([0x16, 0xC0]);
    let irq = [
        0xE6, 0x10, 0xAD, 0x01, 0x18, 0xA9, 0x08, 0x8D, 0x00, 0x18, 0x40,
    ];
    let mut s = Standalone::new(drive(DriveModel::D1541, &code, &irq, None));
    s.run(100);
    let (why, at) = s.run_until(1 << DATA, 300);
    assert_eq!((why, at >= 400), (Stop::Limit, true));
    s.set_line(ATN, true, None);
    assert_eq!(s.bus_low(s.now()), 1 << ATN | 1 << DATA);
    let (why, at) = s.run_until(1 << DATA | 1 << CLK, 10_000);
    assert_eq!(why, Stop::Changed);
    assert!(at < 800);
    assert_eq!(s.drives[0].cpu().pc, 0xC10A);
    assert_eq!(s.bus_low(s.now()), 1 << ATN | 1 << CLK | 1 << DATA);
    let (why, _) = s.run_until(1 << CLK, 500);
    assert_eq!(why, Stop::Limit);
    let (why, at2) = s.run_until(1 << CLK, 0);
    assert_eq!((why, at2 - s.drives[0].cpu().cycles), (Stop::Limit, 0));
}

/// VIA1 PA5 out and high, a 2 MHz loop, then back to 1 MHz.
const FAST: [u8; 20] = [
    0xA9, 0x20, 0x8D, 0x03, 0x18, 0x8D, 0x01, 0x18, 0xE6, 0x10, 0xD0, 0xFC, 0xA9, 0x00, 0x8D, 0x01,
    0x18, 0x4C, 0x11, 0xC0,
];

#[test]
fn the_1571_holds_byte_ready_until_disk_port_access() {
    // BIT $180F / BMI until ready, LDA $1C01, STA $10, loop in place.
    let code = [
        0x2C, 0x0F, 0x18, 0x30, 0xFB, 0xAD, 0x01, 0x1C, 0x85, 0x10, 0x4C, 0x0A, 0xC0,
    ];
    let mut d = drive(DriveModel::D1571, &code, &[], Some(gcr_disk()));
    d.poke(0x1803, PA_SIDE);
    d.poke(0x1C02, 0x6F);
    d.set_halftrack(36);
    d.poke(0x1C00, 0x04);
    d.poke(0x1C0C, 0xEC);
    let mut s = Standalone::new(d);
    s.run(100);
    assert_eq!(s.drives[0].peek(0x180F) & 0x80, 0x80);
    s.drives[0].poke(0x1C0C, 0xEE);
    s.run(200);
    assert_eq!(s.drives[0].peek(0x10), 0x55);
    assert_eq!(s.drives[0].peek(0x180F) & 0x80, 0);
    let saved = s.save();
    for port in [0x1C00, 0x1C01] {
        s.load(&saved).expect("load");
        let d = &mut s.drives[0];
        assert_eq!(d.peek(0x1801) & 0x80, 0);
        let t = d.cpu().cycles;
        d.st_mut().read(port, t, 0);
        assert_eq!(d.peek(0x180F) & 0x80, 0x80);
    }
}

#[test]
fn the_1571_switches_to_2_mhz_and_back() {
    let mut s = Standalone::new(drive(DriveModel::D1571, &FAST, &[], Some(gcr_disk())));
    s.run(20);
    assert_eq!(s.drives[0].hz(), HZ2);
    let turns = s.drives[0].mech().turns(s.drives[0].cpu().cycles);
    s.run(1000);
    let fast = s.drives[0].mech().turns(s.drives[0].cpu().cycles) - turns;
    s.run(5000);
    assert_eq!(s.drives[0].hz(), HZ);
    let turns = s.drives[0].mech().turns(s.drives[0].cpu().cycles);
    s.run(1000);
    let slow = s.drives[0].mech().turns(s.drives[0].cpu().cycles) - turns;
    assert!((slow / fast - 2.0).abs() < 0.02, "{slow} {fast}");
    let mid = s.save();
    s.load(&mid).expect("load");
    assert_eq!(s.save(), mid);
}

#[test]
fn a_state_with_a_disk_that_cannot_turn_is_refused_and_changes_nothing() {
    let mut d = drive(
        DriveModel::D1541,
        &[0x4C, 0x00, 0xC0],
        &[],
        Some(gcr_disk()),
    );
    let good = d.save();
    let rpm = 300.0f64.to_le_bytes();
    let at = good.windows(8).position(|w| w == rpm).expect("the rpm");
    let mut bad = good.clone();
    bad[at..at + 8].copy_from_slice(&1e-9f64.to_le_bytes());
    assert!(d.load(&bad).is_err());
    assert_eq!(d.save(), good);
    let mut off = good.clone();
    let n = off.len();
    off[n - 4..].copy_from_slice(&1u32.to_le_bytes());
    off.extend([0, 0x00, 0x18, 1, 0, 0, 0, 1, 0, 0, 0]);
    assert!(d.load(&off).is_err());
    assert_eq!(d.save(), good);
}

#[test]
fn disks_and_media_out_of_range_are_refused() {
    let r = rom(DriveModel::D1541, &[], &[]);
    for (rpm, wander, index) in [
        (1e-9, (0.0, 1.0), 0.02),
        (f64::NAN, (0.0, 1.0), 0.02),
        (300.0, (300.0, 1.0), 0.02),
        (300.0, (0.0, 0.0), 0.02),
        (300.0, (0.0, 1.0), 1.0),
    ] {
        let disk = Disk {
            rpm,
            wander,
            index_fraction: index,
            ..Disk::default()
        };
        assert!(Drive::new(DriveModel::D1541, &r, 8, Some(disk.clone())).is_err());
        let mut d = Drive::new(DriveModel::D1541, &r, 8, None).expect("a drive");
        assert!(d.insert_disk(disk).is_err());
    }
}

#[test]
fn faults_act_on_cpu_accesses_and_are_saved() {
    let code = [
        0xA9, 0x01, 0x8D, 0x10, 0x05, 0xAD, 0x42, 0x06, 0x85, 0x20, 0x4C, 0x0A, 0xC0,
    ];
    let mut d = drive(DriveModel::D1541, &code, &[], None);
    d.add_fault(Fault::Stuck {
        addr: 0x2642,
        mask: 0x80,
        value: 0x80,
    })
    .expect("stuck");
    d.add_fault(Fault::Coupling {
        aggressor: 0x0510,
        bit: 0x01,
        victim: 0x0511,
    })
    .expect("coupling");
    assert_eq!(
        d.faults()[0],
        Fault::Stuck {
            addr: 0x0642,
            mask: 0x80,
            value: 0x80
        }
    );
    d.run_to(40);
    assert_eq!((d.peek(0x20), d.peek(0x0511)), (0x80, 0x01));
    let state = d.save();
    let mut e = drive(DriveModel::D1541, &code, &[], None);
    e.load(&state).expect("load");
    assert_eq!(e.faults(), d.faults());
    e.clear_faults();
    assert!(e.faults().is_empty() && e.peek(0x0642) == 0);
    assert!(e.add_mirror(0x0400, 0x0800, 0).is_err());
    e.add_mirror(0x0400, 0x0800, 0x200).expect("mirror");
    e.clear_faults();
    e.poke(0x0700, 5);
    assert_eq!(e.peek(0x0500), 5);
}

#[test]
fn data_write_before_host_deadline_is_independent_of_drive_order() {
    for writer in 0..2 {
        let tx = drive(DriveModel::D1541, &[0xA9, 2, 0x8D, 0, 0x18], &[], None);
        let peer = drive(DriveModel::D1541, &[0xEA, 0xEE, 0, 2], &[], None);
        let mut drives = vec![tx, peer];
        drives.swap(0, writer);
        let mut s = Standalone::join(drives, 0.0).unwrap();
        for d in &mut s.drives {
            d.poke(0x1802, 0x1A);
            d.poke(0x1800, 0);
        }
        let edge = s.now() + 6_000;
        let mask = 1 << DATA;
        assert_eq!(s.bus_low(edge) & mask, 0);
        assert_eq!(
            s.run_until_at(&[writer], mask, 20, Some(edge)),
            (Stop::Changed, 6)
        );
        assert_eq!(s.bus_low(edge) & mask, mask);
        assert_eq!(s.drives[1 - writer].cpu().cycles, 2);
        assert_eq!(
            s.run_until_at(&[writer], mask, 20, Some(edge)),
            (Stop::Until, 6)
        );
    }
}

#[test]
fn host_wait_samples_a_peer_behind_the_leader() {
    use hostprog::{HostOpts, HostRun, HostStop, Op, WAIT};

    let leader = drive(DriveModel::D1541, &[0xEE, 0, 2], &[], None);
    let writer = drive(DriveModel::D1541, &[0xA9, 2, 0x8D, 0, 0x18], &[], None);
    let mut s = Standalone::join(vec![leader, writer], 0.0).unwrap();
    for d in &mut s.drives {
        d.poke(0x1802, 0x1A);
        d.poke(0x1800, 0);
    }
    s.set_line(CLK, true, Some(1500));
    assert_eq!(s.run_ticks(1 << CLK, 10000), Some(1500));
    assert_eq!((s.tick(0), s.tick(1)), (6000, 2000));
    let mask = 1 << DATA;
    let poll = Op {
        op: WAIT,
        a: mask | mask << 8,
        d: 1,
        ..Op::default()
    };
    let mut run = HostRun::new(s.now(), 1 << CLK);
    let opts = HostOpts {
        sync: 0,
        ..HostOpts::default()
    };
    assert_eq!(
        hostprog::run(&mut s, &[1, 0], &[poll], 1, None, &opts, &mut run),
        HostStop::Done
    );
    assert_eq!(s.bus_low(s.now()) & mask, mask);
}

#[test]
fn follower_samples_a_host_edge_inside_its_next_instruction() {
    let leader = drive(DriveModel::D1541, &[0xEA], &[], None);
    let reader = drive(DriveModel::D1541, &[0xAD, 0x00, 0x18], &[], None);
    let mut s = Standalone::join(vec![leader, reader], 0.0).unwrap();
    let edge = s.now() + 3_000;
    assert!(s.fence_leader(edge + 10_000, edge));
    s.set_line(DATA, true, Some(edge));
    s.run(5);
    assert_eq!(s.drives[1].cpu().a & 1, 1);
}

#[test]
fn run_until_a_time_stops_short_of_reaching_the_wires_then() {
    let code = [0xAD, 0x00, 0x18, 0x8D, 0x00, 0x02, 0x4C, 0x00, 0xC0];
    let mut s = Standalone::new(drive(DriveModel::D1541, &code, &[], None));
    s.run(100);
    let until = s.now() + 30_250;
    let (why, at) = s.run_until_at(&[0], 0, 1 << 40, Some(until));
    assert_eq!(why, Stop::Until);
    let span = s.drives[0].next_span();
    assert!(s.seen(0) + (span - 1) * 1000 >= until && s.tick(0) < until);
    assert_eq!(at, s.drives[0].cpu().cycles);
    assert_eq!(
        s.run_until_at(&[0], 0, 1 << 40, Some(until)),
        (Stop::Until, at)
    );
    assert_eq!(
        s.run_until_at(&[0], 0, 5, Some(until + 100_000)).0,
        Stop::Limit
    );
    s.drives[0].set_halted(true);
    assert_eq!(s.drives[0].next_span(), 1);
}

#[test]
fn the_cia_delay_is_bounded_and_kept() {
    let mut d = drive(DriveModel::D1571, &[], &[], None);
    assert!(d.set_cia_delay(CIA_DELAY_MAX + 1).is_err());
    d.set_cia_delay(5).expect("delay");
    d.reset();
    assert_eq!(d.cia_delay(), 5);
}

fn canon(d: &mut Drive) -> Vec<u8> {
    let mut out = Vec::new();
    d.canon(&mut out);
    out
}

/// A 1541 spinning the GCR disk under its head at halftrack 36, in read mode.
fn spinning() -> Drive {
    let mut d = drive(
        DriveModel::D1541,
        &[0x4C, 0x00, 0xC0],
        &[],
        Some(gcr_disk()),
    );
    d.poke(0x1C02, 0x6F);
    d.poke(0x1C00, 0x04);
    d.poke(0x1C0C, 0xEE);
    d.set_halftrack(36);
    d
}

#[test]
fn a_fork_runs_as_its_original_and_apart_from_it() {
    let mut d = spinning();
    d.run_to(30_000);
    let mut f = d.fork().expect("a fork");
    assert_eq!(f.save(), d.save());
    assert_eq!(canon(&mut f), canon(&mut d));
    f.run_to(90_000);
    let ahead = f.save();
    assert_eq!(d.cpu().cycles, 30_000);
    d.run_to(90_000);
    assert_eq!(d.save(), ahead);
    let r = rom(DriveModel::D1541, &[], &[]);
    let e = Drive::with_expansion(DriveModel::D1541, &r, 9, None, &[(0x8000, 0xA000)]);
    let mut e = e.expect("expansion");
    e.add_mirror(0x8000, 0xA000, 0x400).expect("a mirror");
    e.poke(0x8001, 0x33);
    let mut g = e.fork().expect("a fork");
    assert_eq!(g.peek(0x8401), 0x33);
    assert_eq!(canon(&mut g), canon(&mut e));
}

#[test]
fn canon_follows_registers_ram_and_the_media_written() {
    let mut d = spinning();
    d.run_to(30_000);
    let base = canon(&mut d);
    let mut f = d.fork().expect("a fork");
    f.cpu_mut().a ^= 1;
    assert_ne!(canon(&mut f), base);
    let mut f = d.fork().expect("a fork");
    f.poke(0x0300, f.peek(0x0300) ^ 1);
    assert_ne!(canon(&mut f), base);
    let mut f = d.fork().expect("a fork");
    assert_eq!(canon(&mut f), base);
    f.poke(0x1C03, 0xFF);
    f.poke(0x1C01, 0x00);
    f.poke(0x1C0C, 0xCE);
    f.run_to(45_000);
    let writing = canon(&mut f);
    f.run_to(60_000);
    let written = canon(&mut f);
    assert_ne!(written, writing);
    assert_ne!(f.disk(), d.disk());
    let mut g = spinning();
    g.load(&f.save()).expect("load");
    assert_eq!(
        canon(&mut g),
        written,
        "the media hash is made again after a write"
    );
    let mut f = d.fork().expect("a fork");
    let mut track = d.disk().tracks[0].1.clone();
    track.cells[100] ^= 1;
    f.set_track((0, 36), track).expect("a track");
    assert_ne!(canon(&mut f), base);
    assert_eq!(canon(&mut d), base);
}

#[test]
fn a_1581_fork_keeps_its_mfm_media_and_canon_follows_it() {
    let mut d = mfm_drive(&[0x4C, 0x00, 0xC0]);
    d.run_to(10_000);
    let base = canon(&mut d);
    let mut f = d.fork().expect("a fork");
    assert_eq!(f.mfm_disk(), d.mfm_disk());
    assert_eq!(canon(&mut f), base);
    f.set_mfm_track((0, 1), &[0x4E; 6000], &[0; 6000])
        .expect("a track");
    assert_ne!(canon(&mut f), base);
    let mut g = d.fork().expect("a fork");
    g.fdc_mut().tracks.clear();
    assert_ne!(canon(&mut g), base);
}

/// An smc trace table: `STA abs` and `INC abs` store A, `LDA zp` reads.
fn smc_table() -> [u16; 256] {
    use crate::trace::{A_ABS, A_ZP, S_A, T_READ, T_WRITE};
    let mut t = [0u16; 256];
    t[0x8D] = A_ABS | T_WRITE | S_A << 6;
    t[0xEE] = A_ABS | T_READ | T_WRITE;
    t[0xA5] = A_ZP | T_READ;
    t
}

/// Stores to RAM, a RAM mirror, VIA1 and (read-modify-write) VIA2, a read, a BRK whose
/// handler returns, then the call's return.
const SMC_CODE: [u8; 22] = [
    0xA9, 0x5A, 0x8D, 0x00, 0x04, 0x8D, 0x10, 0x20, 0x8D, 0x03, 0x18, 0xEE, 0x0F, 0x1C, 0xA5, 0x10,
    0x00, 0xEA, 0x60, 0x00, 0x00, 0x00,
];

#[test]
fn an_smc_trace_gathers_the_lift_facts_of_the_code_run() {
    let mut d = drive(DriveModel::D1541, &[0x4C, 0x00, 0xC0], &[0x40], None);
    for (i, &b) in SMC_CODE.iter().enumerate() {
        d.poke(0x300 + i as u16, b);
    }
    assert!(d.smc_facts().is_none());
    d.call(0x300);
    d.smc_trace(smc_table(), RETURN_TRAP);
    d.run_to(200);
    assert!(d.halted());
    let f = d.smc_facts().expect("armed");
    let code = [0x300, 0x302, 0x305, 0x308, 0x30B, 0x30E, 0x310, 0x312];
    assert_eq!(f.starts, [&code[..], &[0xC100]].concat());
    assert_eq!(
        f.writes,
        [
            (0x0400, vec![0x5A]),
            (0x1803, vec![0x5A]),
            (0x2010, vec![0x5A]),
        ]
    );
    assert_eq!(d.peek(0x0010), 0x5A);
    assert_eq!(
        f.accesses,
        [
            (0x302, true, vec![0x0400]),
            (0x305, true, vec![0x2010]),
            (0x308, true, vec![0x1803]),
            (0x30B, false, vec![0x1C0F]),
            (0x30B, true, vec![0x1C0F]),
            (0x30E, false, vec![0x0010]),
        ]
    );
    assert_eq!(f.entries, [(0xC100, vec![K_BRK])]);
    assert!(f.edges.contains(&(0x310 << 16 | 0xC100)));
    assert!(f.edges.contains(&(0xC100 << 16 | 0x312)));
    assert!(f.banks.iter().all(|(_, b)| b == &[0]));
    assert_eq!(f.heights.last(), Some(&(0xC100, vec![-3])));
    assert_eq!(f.fetches[0], (0x300, vec![0xA9]));
    d.smc_disarm();
    assert!(d.smc_facts().is_none());
}

#[test]
fn an_smc_trace_sees_irq_entries_and_starts_off_in_a_fork() {
    let code = [
        0xA9, 0xC0, 0x8D, 0x0E, 0x18, 0xA9, 0x10, 0x8D, 0x04, 0x18, 0xA9, 0x00, 0x8D, 0x05, 0x18,
        0x58, 0x4C, 0x10, 0xC0,
    ];
    let mut d = drive(DriveModel::D1541, &code, &[0xAD, 0x04, 0x18, 0x40], None);
    d.smc_trace([0; 256], RETURN_TRAP);
    d.run_to(400);
    let f = d.smc_facts().expect("armed");
    assert_eq!(f.entries, [(0xC100, vec![SMC_IRQ])]);
    assert!(f.writes.is_empty() && f.accesses.is_empty());
    let mut g = d.fork().expect("a fork");
    assert!(g.smc_facts().is_none());
    assert_eq!(g.save(), d.save());
}

/// At `$0300` in RAM: `LDX #$01`, `INC $0400`, `LDA $17FF,X` (a dummy read of `$1700`, then
/// VIA1 port B), `JMP $0302`.
const STOPPING: [u8; 11] = [
    0xA2, 0x01, 0xEE, 0x00, 0x04, 0xBD, 0xFF, 0x17, 0x4C, 0x02, 0x03,
];

/// A 1541 whose reset jumps to [`STOPPING`] in its RAM.
fn stopping() -> Drive {
    let mut d = drive(DriveModel::D1541, &[0x4C, 0x00, 0x03], &[], None);
    for (i, &b) in STOPPING.iter().enumerate() {
        d.poke(0x0300 + i as u16, b);
    }
    d
}

/// Run `d` alone to cycle `until` or its next stop: the stop, the CPU's pc and cycle.
fn stop(d: &mut Drive, until: u64) -> (Option<WpStop>, u16, u64) {
    d.last_stop = None;
    let c = d.run_to(until);
    (d.last_stop.clone(), d.cpu().pc, c)
}

#[test]
fn a_breakpoint_stops_before_its_instruction_and_resuming_runs_it() {
    let mut d = stopping();
    assert!(!d.stops() && d.wp().is_none());
    let b = d.wp_mut().add_break(0x0305);
    assert!(d.stops());
    let (s, pc, c) = stop(&mut d, 1000);
    assert_eq!(
        s,
        Some(WpStop::Break {
            pc: 0x0305,
            cycle: 11
        })
    );
    assert_eq!((pc, c), (0x0305, 11));
    let (s, pc, c) = stop(&mut d, 1000);
    assert_eq!(
        s,
        Some(WpStop::Break {
            pc: 0x0305,
            cycle: 25
        })
    );
    assert_eq!((pc, c), (0x0305, 25));
    assert!(d.wp_mut().remove_break(b) && !d.stops());
    assert_eq!(stop(&mut d, 1000).0, None);
}

fn watch(lo: u16, hi: u16, read: bool, write: bool, dummy: bool) -> Watchpoint {
    Watchpoint {
        id: 0,
        lo,
        hi,
        read,
        write,
        value: None,
        mask: 0xFF,
        changed: false,
        dummy,
    }
}

#[test]
fn hits_stop_at_the_next_instruction_in_order_with_a_breakpoint_owed_behind() {
    let mut d = stopping();
    d.poke(0x0400, 0x41);
    let w = d.wp_mut().add(watch(0x0400, 0x0400, true, true, true));
    let b = d.wp_mut().add_break(0x0305);
    let hit = |cycle, value, old| {
        Some(WpStop::Watch(Hit {
            pc: 0x0302,
            addr: 0x0400,
            value,
            old,
            targets: vec![w],
            cycle,
            dummy: false,
            chip: 0,
            bank: None,
        }))
    };
    assert_eq!(stop(&mut d, 1000), (hit(8, 0x41, None), 0x0305, 11));
    assert_eq!(
        (d.wp().map(|w| w.hits.len()), d.pending_break()),
        (Some(1), Some(b))
    );
    assert_eq!(stop(&mut d, 1000), (hit(10, 0x42, Some(0x41)), 0x0305, 11));
    let brk = Some(WpStop::Break {
        pc: 0x0305,
        cycle: 11,
    });
    assert_eq!(stop(&mut d, 1000), (brk, 0x0305, 11));
    assert_eq!(d.pending_break(), None);
    assert_eq!(stop(&mut d, 1000), (hit(22, 0x42, None), 0x0305, 25));
    d.wp_mut().drop_hits();
    assert_eq!(d.pending_break(), None);
    assert_eq!(stop(&mut d, 1000), (hit(36, 0x43, None), 0x0305, 39));
}

#[test]
fn a_dummy_read_of_the_chips_hits_as_the_device_sees_it() {
    let mut d = stopping();
    let w = d.wp_mut().add(watch(0x1700, 0x1800, true, false, true));
    let Some(WpStop::Watch(a)) = stop(&mut d, 1000).0 else {
        panic!("no hit");
    };
    let Some(WpStop::Watch(b)) = stop(&mut d, 1000).0 else {
        panic!("no hit");
    };
    let chip = |h: &Hit| CHIPS[h.chip as usize];
    assert_eq!(
        (a.addr, a.dummy, chip(&a), a.cycle),
        (0x1700, true, "open", 14)
    );
    assert_eq!(
        (b.addr, b.dummy, chip(&b), b.cycle),
        (0x1800, false, "via1", 15)
    );
    assert_eq!((a.pc, b.pc, a.targets), (0x0305, 0x0305, vec![w]));
    let mut quiet = stopping();
    quiet
        .wp_mut()
        .add(watch(0x1700, 0x1800, true, false, false));
    let Some(WpStop::Watch(only)) = stop(&mut quiet, 1000).0 else {
        panic!("no hit");
    };
    assert_eq!((only.addr, only.cycle), (0x1800, 15));
}

#[test]
fn a_fork_resumes_past_the_stop_as_its_original() {
    let mut d = stopping();
    d.wp_mut().add_break(0x0305);
    stop(&mut d, 1000);
    let mut f = d.fork().expect("a fork");
    assert!(f.wp().is_none() && f.last_stop.is_none());
    f.wp_mut().add_break(0x0305);
    assert_eq!(stop(&mut f, 1000), stop(&mut d, 1000));
    assert_eq!(canon(&mut f), canon(&mut d));
}

fn step_at(pc: u16, cycle: i64) -> Option<WpStop> {
    Some(WpStop::Step {
        pc,
        cycle,
        entered: false,
    })
}

#[test]
fn a_step_stops_at_the_next_instruction_start_and_waits_while_cut_short() {
    let mut d = stopping();
    assert_eq!(
        d.step(),
        Ok(Goal {
            cycle: 1,
            step: true
        })
    );
    assert!(d.stops());
    assert_eq!(stop(&mut d, 1000), (step_at(0x0300, 3), 0x0300, 3));
    assert!(d.goal().is_none() && !d.stops());
    d.step().expect("a step");
    assert_eq!(stop(&mut d, 4), (None, 0x0302, 5));
    assert_eq!(d.step().map(|g| g.cycle), Ok(4));
    assert_eq!(stop(&mut d, 1000), (step_at(0x0302, 5), 0x0302, 5));
    d.wp_mut().add_break(0x0305);
    d.step().expect("a step");
    let brk = Some(WpStop::Break {
        pc: 0x0305,
        cycle: 11,
    });
    assert_eq!(stop(&mut d, 1000), (brk, 0x0305, 11));
    assert!(d.goal().is_none());
}

#[test]
fn a_run_to_a_cycle_stops_at_the_first_instruction_start_at_or_after_it() {
    let mut d = stopping();
    assert_eq!(d.until(6).map(|g| g.step), Ok(false));
    assert_eq!(stop(&mut d, 1000), (step_at(0x0305, 11), 0x0305, 11));
    assert!(d.until(10).unwrap_err().contains("past 10"));
    d.until(11).expect("a goal");
    assert_eq!(stop(&mut d, 1000), (step_at(0x0305, 11), 0x0305, 11));
    d.until(30).expect("a goal");
    d.step().expect("a step");
    assert_eq!(d.goal().map(|g| g.cycle), Some(12));
    d.drop_goal();
    assert!(d.goal().is_none());
    d.set_halted(true);
    assert!(d.step().unwrap_err().contains("halted"));
    assert!(d.until(100).is_err());
}

/// The (cycle, pc) of each instruction start `d`'s history holds, oldest first.
fn starts(d: &Drive) -> Vec<(u64, u16)> {
    d.history.rows.iter().map(|r| (r.clock, r.pc)).collect()
}

#[test]
fn the_history_keeps_the_latest_instruction_starts_and_changes_nothing() {
    let (mut d, mut plain) = (stopping(), stopping());
    d.history = crate::machine::History::new(3);
    assert_eq!(stop(&mut d, 20), (None, 0x0305, 25));
    assert_eq!(starts(&d), [(11, 0x0305), (16, 0x0308), (19, 0x0302)]);
    assert_eq!(d.history.rows[2].bytes, [0xEE, 0x00, 0x04]);
    plain.run_to(20);
    assert_eq!(canon(&mut d), canon(&mut plain));
}

#[test]
fn the_history_holds_a_stopped_instruction_once_when_it_runs() {
    let mut d = stopping();
    d.history = crate::machine::History::new(16);
    d.wp_mut().add_break(0x0305);
    assert_eq!(stop(&mut d, 1000).2, 11);
    assert_eq!(starts(&d), [(0, 0xC000), (3, 0x0300), (5, 0x0302)]);
    assert_eq!(stop(&mut d, 1000).2, 25);
    d.step().expect("a step");
    assert_eq!(stop(&mut d, 1000), (step_at(0x0308, 30), 0x0308, 30));
    assert_eq!(
        starts(&d)[3..],
        [(11, 0x0305), (16, 0x0308), (19, 0x0302), (25, 0x0305)]
    );
}
