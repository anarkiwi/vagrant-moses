//! The keyboard matrix and chip-state seeding on bare chips over a scheduler.

use moses_core::cia::Cia;
use moses_core::lines::{Lines, CIA, VIDEO};
use moses_core::sched::{Sched, E_CLEAR_INT, PHI2};
use moses_core::vic::Vic;

/// Fire every chip event due up to cycle `cycle`'s PHI1, then stand at its PHI2.
fn to(cycle: i64, s: &mut Sched, ln: &mut Lines, cia: &mut Cia, vic: &mut Vic) {
    while let Some(ev) = s.pop_due(cycle << 1) {
        if cia.owns(ev) {
            cia.fire(ev, s, ln);
        } else if ev != E_CLEAR_INT {
            vic.fire(ev, s, ln);
        }
    }
    s.now = cycle << 1 | PHI2;
}

fn chips() -> (Sched, Lines, Cia, Vic) {
    let (mut s, ln) = (Sched::new(), Lines::new());
    let (mut cia, mut vic) = (Cia::new(0, false, false), Vic::new(false, 312, 63));
    cia.reset(&mut s);
    vic.reset(&mut s);
    (s, ln, cia, vic)
}

#[test]
fn keys_pull_the_other_port_low() {
    let (mut s, mut ln, mut cia, _) = chips();
    cia.keys[1] = 0x24;
    cia.keys[7] = 0x10;
    for (addr, value) in [(2, 0xFF), (3, 0x00), (0, 0xFD)] {
        cia.write(addr, value, &mut s, &mut ln);
    }
    assert_eq!(cia.read(1, &mut s, &mut ln), 0xDB);
    cia.write(0, 0x00, &mut s, &mut ln);
    assert_eq!(cia.read(1, &mut s, &mut ln), 0xCB);
    for (addr, value) in [(2, 0x00), (3, 0xFF), (1, 0xEF)] {
        cia.write(addr, value, &mut s, &mut ln);
    }
    assert_eq!(cia.read(0, &mut s, &mut ln), 0x7F);
    cia.write(1, 0xDB, &mut s, &mut ln);
    assert_eq!(cia.read(0, &mut s, &mut ln), 0xFD);
}

#[test]
fn a_seeded_timer_underflows_after_its_counter_then_every_latch_plus_one() {
    let (mut s, mut ln, mut cia, mut vic) = chips();
    to(10, &mut s, &mut ln, &mut cia, &mut vic);
    cia.seed_icr(0x01);
    cia.seed_timer(0, 20, 99, 0x01, &mut s, &mut ln);
    assert_eq!(
        (cia.t[0].timer, cia.t[0].latch, cia.icr_mask()),
        (20, 99, 1)
    );
    let mut raises = vec![];
    for cycle in 11..400 {
        to(cycle, &mut s, &mut ln, &mut cia, &mut vic);
        if ln.asserted[CIA] {
            raises.push(cycle);
            cia.read(13, &mut s, &mut ln);
        }
    }
    assert_eq!(raises, [31, 131, 231, 331]);
}

#[test]
fn a_seeded_beam_steals_the_badline_and_raises_the_compare_line() {
    let (mut s, mut ln, mut cia, mut vic) = chips();
    to(5, &mut s, &mut ln, &mut cia, &mut vic);
    vic.write(0x11, 0x1B, &mut s, &mut ln);
    vic.write(0x1A, 0x01, &mut s, &mut ln);
    vic.seed_raster_compare(0x34, &mut s, &mut ln);
    assert!(vic.seed_beam(0x33, 30, &mut s, &mut ln));
    assert!(!ln.rdy);
    assert!(!vic.seed_beam(312, 0, &mut s, &mut ln));
    assert!(vic.seed_beam(0x33, 10, &mut s, &mut ln));
    assert!(ln.rdy);
    let (mut low, mut raised) = (vec![], None);
    for cycle in 6..200 {
        to(cycle, &mut s, &mut ln, &mut cia, &mut vic);
        if !ln.rdy {
            low.push(cycle);
        }
        if ln.asserted[VIDEO] && raised.is_none() {
            raised = Some(cycle);
        }
    }
    assert_eq!(low, (7..50).collect::<Vec<_>>());
    assert_eq!(raised, Some(6 + 63 - 10));
}

#[test]
fn joysticks_restore_and_the_cia2_level_survive_save_and_load() {
    let (mut s, mut ln, mut cia, mut vic) = chips();
    cia.joy = [0x08, 0x11];
    ln.cia_nmi(&s, true);
    let (mut cia_out, mut ln_out) = (Vec::new(), Vec::new());
    cia.save(&mut cia_out);
    ln.save(&mut ln_out);
    assert_eq!(
        (cia_out.len(), ln_out.len()),
        (Cia::SAVE_LEN, Lines::SAVE_LEN)
    );
    let (_, mut ln2, mut cia2, _) = chips();
    cia2.load(&mut &cia_out[..]);
    ln2.load(&mut &ln_out[..]);
    assert_eq!(
        (cia2.joy, ln2.restore, ln2.nmi_cia),
        ([0x08, 0x11], false, true)
    );
    assert_eq!(cia2.read(0, &mut s, &mut ln), 0xEE);
    assert_eq!(cia2.read(1, &mut s, &mut ln), 0xF7);
    to(3, &mut s, &mut ln, &mut cia, &mut vic);
    ln2.cia_nmi(&s, true);
    ln2.set_restore(true, 6);
    assert!(ln2.buf.is_empty());
}

#[test]
fn each_restore_press_pulses_the_nmi_line_unless_cia2_holds_it() {
    let (s, mut ln, ..) = chips();
    ln.set_restore(true, 7);
    ln.set_restore(false, 8);
    ln.set_restore(true, 9);
    ln.cia_nmi(&s, true);
    ln.set_restore(true, 10);
    ln.cia_nmi(&s, false);
    ln.cia_nmi(&s, true);
    let t = s.time(moses_core::sched::PHI1);
    assert_eq!(ln.buf, vec![(7, 0), (9, 0), (t, 0), (t, 0)]);
    assert!(!ln.restore);
    assert!(ln.nmi);
}

#[test]
fn beam_at_and_cycle_of_invert_from_the_reset_beam() {
    let (mut s, mut ln, mut cia, mut vic) = chips();
    assert_eq!(vic.beam_at(0), (0, 311, 0));
    assert_eq!(vic.beam_at(63), (1, 0, 0));
    to(1000, &mut s, &mut ln, &mut cia, &mut vic);
    assert_eq!(vic.beam_origin(), 311 * 63);
    for t in [-70_000, -1, 0, 62, 63, 19_655, 19_656, 1_000_000] {
        let (f, l, c) = vic.beam_at(t);
        assert_eq!(vic.cycle_of(f, l, c), t);
    }
}
