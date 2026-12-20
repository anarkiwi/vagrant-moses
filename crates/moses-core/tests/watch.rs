//! Data watchpoints and pc breakpoints on hand-laid opcodes: the bus cycle each access is
//! placed on, under RDY stalls, against the 6510's documented cycle order.

use moses_core::machine::{BRK_LAYOUT, DA, F, M_INDY, R, W, X2};
use moses_core::wp::{Hit, Stop, Watchpoint};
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

fn image() -> Box<[u8; 0x10000]> {
    Box::new([0; 0x10000])
}

/// `LDA (zp),Y`, `STA abs` and `JMP abs` as `Machine.LAYOUTS` lays them out.
fn layouts() -> Vec<Layout> {
    let mut table = vec![Layout::default(); BRK_LAYOUT];
    let ops: [(usize, &[u8], i32, u8); 3] = [
        (0xB1, &[R, R, X2, DA, R, F], 5, M_INDY),
        (0x8D, &[R, R, W, F], 2, 0),
        (0x4C, &[R, R, F], 2, 0),
    ];
    for (op, ents, exec_at, mode) in ops {
        table[op] = Layout {
            ents: ents.to_vec(),
            exec_at,
            rmw: false,
            mode,
            base: (op as i32) << 3,
            branch: None,
        };
    }
    table
}

const START: i64 = 2000;

/// `LDA ($FB),Y` / `STA $C100` / `JMP $1000` with `$FB` pointing at `$C000`, decoded at
/// [`START`], watching reads of the pointer and its target and writes of `$C100`.
fn core() -> Core {
    let mut ram = image();
    ram[0x1000..0x1008].copy_from_slice(&[0xB1, 0xFB, 0x8D, 0x00, 0xC1, 0x4C, 0x00, 0x10]);
    (ram[0xFB], ram[0xFC], ram[0xC000]) = (0x00, 0xC0, 0x5A);
    let mut c = Core::new(Config {
        ntsc: false,
        cia_new: false,
        ram,
        roms: [image(), image(), image()],
        layouts: layouts(),
        sids: vec![(0xD400, SidDev::Host(0))],
        custom_sink: false,
        lines: 312,
        cycles_per_line: 63,
        reu: None,
    });
    c.reset(&mut Quiet, 0x1000, START);
    let wp = c.s.wp.get_or_insert_with(Box::default);
    for (lo, hi, read) in [
        (0xFB, 0xFC, true),
        (0xC000, 0xC000, true),
        (0xC100, 0xC100, false),
    ] {
        wp.add(Watchpoint {
            id: 0,
            lo,
            hi,
            read,
            write: !read,
            value: None,
            mask: 0xFF,
            changed: false,
            dummy: true,
        });
    }
    c
}

/// Run one cycle at a time to `limit`, RDY low on the cycles in `stalled`; the hits stopped
/// at, as `(addr, cycle)`.
fn hits(c: &mut Core, limit: i64, stalled: &[i64]) -> Vec<(u16, i64)> {
    let mut out = Vec::new();
    while c.t < limit {
        c.s.ln.rdy = !stalled.contains(&c.t);
        let t = c.t;
        c.run(&mut Quiet, t + 1);
        if let Some(Stop::Watch(Hit { addr, cycle, .. })) = c.last_stop {
            out.push((addr, cycle));
        }
    }
    out
}

/// The watchpoint hit the last run stopped at.
fn stopped(c: &Core) -> Option<Hit> {
    match &c.last_stop {
        Some(Stop::Watch(h)) => Some(h.clone()),
        _ => None,
    }
}

#[test]
fn accesses_land_on_their_bus_cycles() {
    // LDA (zp),Y without a page cross: pointer bytes on cycles 2 and 3, data on 4; STA abs
    // writes on its cycle 3, the LDA's next fetch being its cycle 0.
    let mut c = core();
    let got = hits(&mut c, START + 10, &[]);
    let lda = START;
    let sta = lda + 5;
    assert_eq!(
        got,
        [
            (0xFB, lda + 2),
            (0xFC, lda + 3),
            (0xC000, lda + 4),
            (0xC100, sta + 3)
        ]
    );
}

#[test]
fn a_rdy_stall_delays_the_accesses_after_it() {
    // RDY low over cycles 3 and 4 holds the pointer's high byte read until cycle 5; the data
    // read follows on 6 and the STA, decoded on 7, writes on 10.
    let mut c = core();
    let got = hits(&mut c, START + 12, &[START + 3, START + 4]);
    let lda = START;
    assert_eq!(
        got,
        [
            (0xFB, lda + 2),
            (0xFC, lda + 5),
            (0xC000, lda + 6),
            (0xC100, lda + 10)
        ]
    );
}

#[test]
fn a_hit_stops_at_the_next_decode_with_the_instruction_s_pc() {
    let mut c = core();
    c.run(&mut Quiet, START + 100);
    let hit = stopped(&c).expect("a hit");
    assert_eq!(
        (hit.pc, hit.addr, hit.value, hit.old),
        (0x1000, 0xFB, 0x00, None)
    );
    assert!(c.stop && c.boundary());
    // Two more hits of the same LDA wait: each later run stops at once, at the same decode.
    let t = c.t;
    c.run(&mut Quiet, START + 100);
    assert_eq!(stopped(&c).map(|h| h.addr), Some(0xFC));
    c.run(&mut Quiet, START + 100);
    assert_eq!(stopped(&c).map(|h| (h.addr, h.value)), Some((0xC000, 0x5A)));
    assert_eq!(c.t, t);
    c.run(&mut Quiet, START + 100);
    let hit = stopped(&c).expect("the store");
    assert_eq!(
        (hit.pc, hit.addr, hit.value, hit.old),
        (0x1002, 0xC100, 0x5A, Some(0))
    );
    assert_eq!(c.cpu.pc, 0x1005);
}

#[test]
fn without_watchpoints_the_run_is_the_same() {
    let mut watched = core();
    let mut plain = core();
    plain.s.wp = None;
    let end = START + 60;
    let mut stops = 0;
    while watched.t < end {
        watched.run(&mut Quiet, end);
        stops += watched.last_stop.is_some() as u32;
    }
    plain.run(&mut Quiet, end);
    assert!(stops > 10, "{stops}");
    watched.s.wp = None;
    assert_eq!(
        moses_core::digest::digest(&watched, None),
        moses_core::digest::digest(&plain, None)
    );
    assert_eq!(watched.t, plain.t);
}

#[test]
fn removing_a_watchpoint_drops_its_waiting_hits() {
    let mut c = core();
    c.run(&mut Quiet, START + 5);
    let wp = c.s.wp.as_deref_mut().unwrap();
    assert_eq!(wp.hits.len(), 3);
    assert!(wp.remove(0));
    assert!(!wp.remove(0));
    assert_eq!(wp.hits.len(), 1);
    assert_eq!(wp.list().len(), 2);
}

#[test]
fn a_breakpoint_stops_at_its_decode_behind_the_hits_waiting_there() {
    // The STA's write hit waits at the JMP's decode, on cycle 9, ahead of the breakpoint
    // there: the next run starting at that decode stops at the breakpoint, the one after
    // moves on.
    let mut c = core();
    c.s.wp.as_deref_mut().unwrap().add_break(0x1005);
    let mut got = Vec::new();
    while c.t < START + 14 {
        c.run(&mut Quiet, START + 14);
        got.push(match &c.last_stop {
            Some(Stop::Watch(h)) => (h.addr, h.targets.clone(), c.t),
            Some(Stop::Break { pc, cycle }) => (*pc, vec![], *cycle),
            Some(Stop::Step { .. }) => unreachable!("a C64 never steps"),
            None => break,
        });
        if c.s.wp.as_deref().unwrap().owed.is_some() {
            assert_eq!(c.cpu.pc, 0x1005);
        }
    }
    let sta = START + 5;
    assert_eq!(
        got,
        [
            (0xFB, vec![0], sta + 1),
            (0xFC, vec![0], sta + 1),
            (0xC000, vec![1], sta + 1),
            (0xC100, vec![2], sta + 5),
            (0x1005, vec![], sta + 4),
        ]
    );
    assert_eq!(c.cpu.pc, 0x1000);
    assert!(c.s.wp.as_deref().unwrap().owed.is_none());
}

#[test]
fn a_breakpoint_owed_lapses_when_its_breakpoint_goes_or_the_hits_are_dropped() {
    let at_jmp = |c: &mut Core| {
        let id = c.s.wp.as_deref_mut().unwrap().add_break(0x1005);
        while !matches!(&c.last_stop, Some(Stop::Watch(h)) if h.addr == 0xC100) {
            c.run(&mut Quiet, START + 14);
        }
        assert!(c.s.wp.as_deref().unwrap().owed.is_some());
        id
    };
    let mut c = core();
    let id = at_jmp(&mut c);
    let wp = c.s.wp.as_deref_mut().unwrap();
    let again = wp.add_break(0x1005);
    assert!(wp.remove_break(id));
    assert!(wp.owed.is_some());
    assert!(wp.remove_break(again));
    assert!(wp.owed.is_none());
    let mut d = core();
    at_jmp(&mut d);
    d.s.wp.as_deref_mut().unwrap().drop_hits();
    assert!(d.s.wp.as_deref().unwrap().owed.is_none());
    for e in [&mut c, &mut d] {
        e.run(&mut Quiet, START + 14);
        assert_eq!((e.last_stop.clone(), e.t), (None, START + 14));
    }
}
