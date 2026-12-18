use super::standalone::Standalone;
use super::*;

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
    let f = drive(DriveModel::D1571, &[], &[], None);
    assert_eq!(f.peek(0x6123), 0x61);
    assert_eq!(f.peek(0x4567), 0);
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
    s.set_trace(true);
    s.run(200);
    assert_eq!(s.bus_low(), 0);
    s.set_line(ATN, true);
    s.run(200);
    assert_eq!(s.drive.peek(0x10), 1);
    assert_eq!(s.bus_low(), 1 << ATN | 1 << DATA);
    s.set_line(ATN, false);
    s.run(200);
    assert_eq!(s.bus_low(), 0);
    assert_eq!(s.drive.peek(0x10), 1);
    let t = s.take_trace();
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
