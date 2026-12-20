//! The datasette on a core idling in a `JMP` loop: edges on FLAG at their cycles, the motor
//! gating the tape, the sense line and the write log.

use moses_core::machine::{BRK_LAYOUT, F, R};
use moses_core::tape::Button;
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

fn idle() -> Core {
    let mut layouts = vec![Layout::default(); BRK_LAYOUT];
    layouts[0x4C] = Layout {
        ents: vec![R, R, F],
        exec_at: 2,
        base: 0x4C << 3,
        ..Layout::default()
    };
    let mut ram = Box::new([0u8; 0x10000]);
    ram[0x1000..0x1003].copy_from_slice(&[0x4C, 0x00, 0x10]);
    let mut c = Core::new(Config {
        ntsc: false,
        cia_new: false,
        ram,
        roms: [0, 1, 2].map(|_| Box::new([0u8; 0x10000])),
        layouts,
        sids: vec![(0xD400, SidDev::Host(0))],
        custom_sink: false,
        lines: 312,
        cycles_per_line: 63,
        reu: None,
    });
    c.reset(&mut Quiet, 0x1000, 2000);
    c
}

fn flagged(c: &Core) -> bool {
    let mut f = c.fork().unwrap();
    f.s.io_get(&mut Quiet, 0xDC0D) & 0x10 != 0
}

#[test]
fn an_edge_falls_on_flag_at_its_cycle() {
    let mut c = idle();
    assert!(!c.tape_button(Button::Play));
    c.insert_tape(vec![300, 200, 50]);
    assert_eq!(c.peek(&mut Quiet, 1) & 0x10, 0x10);
    assert!(c.tape_button(Button::Play));
    assert_eq!(c.peek(&mut Quiet, 1) & 0x10, 0);
    c.run(&mut Quiet, 2100);
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 0);
    c.poke(1, 0x17);
    assert!(c.s.tape.as_ref().unwrap().motor);
    c.run(&mut Quiet, 2400);
    assert!(!flagged(&c));
    c.run(&mut Quiet, 2401);
    assert!(flagged(&c));
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 1);
    c.run(&mut Quiet, 2500);
    c.poke(1, 0x37);
    c.run(&mut Quiet, 9000);
    let tape = c.s.tape.as_ref().unwrap();
    assert_eq!((tape.pos, tape.until_edge(c.t)), (1, Some(100)));
    c.poke(1, 0x17);
    c.run(&mut Quiet, 9100);
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 1);
    c.run(&mut Quiet, 9101);
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 2);
    assert!(c.tape_button(Button::Record));
    c.s.io_get(&mut Quiet, 0xDC0D);
    c.run(&mut Quiet, 9200);
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 3);
    assert!(!flagged(&c));
    assert_eq!(c.s.inputs.next, i64::MAX);
    assert!(c.eject_tape().is_some());
    assert_eq!(c.peek(&mut Quiet, 1) & 0x10, 0x10);
}

#[test]
fn a_fork_runs_its_tape_alike() {
    let mut c = idle();
    c.insert_tape((1..400).map(|i| 37 + (i * 13) % 101).collect());
    c.tape_button(Button::Play);
    c.poke(1, 0x07);
    c.run(&mut Quiet, 5000);
    let mut f = c.fork().unwrap();
    c.run(&mut Quiet, 20_000);
    f.run(&mut Quiet, 20_000);
    let (a, b) = (c.s.tape.as_ref().unwrap(), f.s.tape.as_ref().unwrap());
    assert_eq!((a.pos, a.until_edge(c.t)), (b.pos, b.until_edge(f.t)));
    assert_eq!(
        moses_core::digest::digest(&c, None),
        moses_core::digest::digest(&f, None)
    );
    f.eject_tape();
    assert_ne!(
        moses_core::digest::digest(&c, None),
        moses_core::digest::digest(&f, None)
    );
}

#[test]
fn seeking_replaces_the_pending_edge_and_winding_cancels_it() {
    let mut c = idle();
    assert!(!c.tape_seek_at(0, c.t));
    c.insert_tape(vec![100, 200, 300]);
    c.poke(1, 0x17);
    c.tape_button(Button::Play);
    c.run(&mut Quiet, 2050);
    assert!(c.tape_seek_at(1, c.t));
    assert!(!c.tape_seek_at(4, c.t));
    c.run(&mut Quiet, 2250);
    assert!(!flagged(&c));
    c.run(&mut Quiet, 2251);
    assert!(flagged(&c));
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 2);
    c.s.io_get(&mut Quiet, 0xDC0D);
    c.tape_button(Button::Rewind);
    c.run(&mut Quiet, 3000);
    assert!(!flagged(&c));
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 0);
    c.tape_button(Button::Forward);
    c.run(&mut Quiet, 4000);
    assert!(!flagged(&c));
    assert_eq!(c.s.tape.as_ref().unwrap().pos, 3);
}
