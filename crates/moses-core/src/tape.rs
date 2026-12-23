//! A datasette on the cassette port: the motor (`$01` bit 5), the sense line (`$01` bit 4),
//! the write line (`$01` bit 3) and the read line, CIA 1's FLAG.
//!
//! A tape is a list of pulses, each the cycles of tape motion from one falling edge of the
//! read line to the next. The tape moves while the motor runs and PLAY (or RECORD) is held;
//! edge `k` falls once the tape has moved `pulses[0] + ... + pulses[k]` cycles. The edges
//! reach the run loop through [`Inputs::set_tape`], so a machine without a tape, or with
//! its tape stopped, pays nothing per cycle.

use std::sync::Arc;

use crate::digest::hash;
use crate::inputs::Inputs;
use crate::wire::Wire;

/// The port bits the datasette uses.
pub const WRITE: u8 = 0x08;
pub const SENSE: u8 = 0x10;
pub const MOTOR: u8 = 0x20;

/// The datasette's keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Stop = 0,
    Play = 1,
    Record = 2,
    Rewind = 3,
    Forward = 4,
}

/// The datasette and its tape.
#[derive(Clone, Debug)]
pub struct Tape {
    pulses: Arc<[u32]>,
    hash: u128,
    /// Edges passed: the index of the pulse under the head.
    pub pos: usize,
    /// Motion cycles to the next edge while the tape stands.
    left: i64,
    /// The cycle of the next edge while the tape moves.
    due: i64,
    /// The motor line as the port drives it.
    pub motor: bool,
    pub button: Button,
    /// The write line as the port drives it.
    pub write: bool,
    /// The write line's changes while recording, as `(cycle, level)`.
    pub written: Vec<(i64, bool)>,
}

/// Whether the port `(ddr, data)` runs the motor: bit 5 driven low, or not driven.
pub fn motor_on(ddr: u8, data: u8) -> bool {
    ddr & data & MOTOR == 0
}

/// The write line's level for the port `(ddr, data)`: an undriven line reads high.
pub fn write_level(ddr: u8, data: u8) -> bool {
    (!ddr | data) & WRITE != 0
}

impl Tape {
    pub(crate) fn checkpoint(
        &mut self,
        io: &mut crate::machine::checkpoint::Codec,
    ) -> crate::machine::checkpoint::Result<()> {
        io.expect(self.hash)?;
        let mut pos = self.pos as u64;
        io.field(&mut pos)?;
        if pos > self.pulses.len() as u64 {
            return Err("invalid tape position");
        }
        self.pos = pos as usize;
        let mut key = self.button as u8;
        io.field(&mut key)?;
        self.button = Self::button_from(key)?;
        crate::machine::checkpoint::fields!(io, self, left, due, motor, write);
        io.pairs(&mut self.written)?;
        Ok(())
    }

    pub(crate) fn button_from(v: u8) -> Result<Button, &'static str> {
        [
            Button::Stop,
            Button::Play,
            Button::Record,
            Button::Rewind,
            Button::Forward,
        ]
        .get(v as usize)
        .copied()
        .ok_or("invalid tape control")
    }
    /// A tape of `pulses` (cycles, each at least 1) at its start, every key up, the port
    /// lines as `(ddr, data)` drive them.
    pub fn new(pulses: Vec<u32>, ddr: u8, data: u8) -> Tape {
        let pulses: Vec<u32> = pulses.into_iter().map(|p| p.max(1)).collect();
        let mut bytes = Vec::with_capacity(pulses.len() * 4);
        pulses.iter().for_each(|p| p.put(&mut bytes));
        Tape {
            hash: hash(&bytes),
            left: pulses.first().map_or(0, |&p| p as i64),
            pulses: pulses.into(),
            pos: 0,
            due: i64::MAX,
            motor: motor_on(ddr, data),
            button: Button::Stop,
            write: write_level(ddr, data),
            written: Vec::new(),
        }
    }

    pub fn pulses(&self) -> &[u32] {
        &self.pulses
    }

    /// Whether the tape moves under the head.
    pub fn moving(&self) -> bool {
        self.motor && matches!(self.button, Button::Play | Button::Record)
    }

    /// Whether the tape moves with RECORD held.
    pub fn recording(&self) -> bool {
        self.motor && self.button == Button::Record
    }

    /// Motion cycles from cycle `t` to the next edge; `None` past the last.
    pub fn until_edge(&self, t: i64) -> Option<i64> {
        if self.pos >= self.pulses.len() {
            None
        } else if self.moving() {
            Some(self.due - t)
        } else {
            Some(self.left)
        }
    }

    /// Move to the start of a pulse or the end of the tape, preserving the controls.
    pub fn seek(&mut self, pulse: usize, t: i64, inputs: &mut Inputs) -> bool {
        if pulse > self.pulses.len() {
            return false;
        }
        self.pos = pulse;
        self.left = self.pulses.get(pulse).map_or(0, |&p| p as i64);
        self.arm(t, inputs);
        true
    }

    /// A wind key positions the tape immediately and holds the sense line low.
    pub fn press(&mut self, button: Button, t: i64, inputs: &mut Inputs) {
        let target = match button {
            Button::Rewind => 0,
            Button::Forward => self.pulses.len(),
            _ => return self.set(self.motor, button, t, inputs),
        };
        self.button = button;
        self.seek(target, t, inputs);
    }

    /// Set the motor and the keys at cycle `t`, stopping or starting the tape.
    pub fn set(&mut self, motor: bool, button: Button, t: i64, inputs: &mut Inputs) {
        if self.moving() && self.pos < self.pulses.len() {
            self.left = self.due - t;
        }
        (self.motor, self.button) = (motor, button);
        self.arm(t, inputs);
    }

    fn arm(&mut self, t: i64, inputs: &mut Inputs) {
        if self.moving() && self.pos < self.pulses.len() {
            self.due = t + self.left;
            inputs.set_tape(self.due);
        } else {
            self.due = i64::MAX;
            inputs.set_tape(i64::MAX);
        }
    }

    /// The port changed at cycle `t` (a CPU store's write cycle, a host's poke at the
    /// machine's cycle): follow its motor and write lines.
    pub fn port(&mut self, ddr: u8, data: u8, t: i64, inputs: &mut Inputs) {
        let write = write_level(ddr, data);
        if write != self.write {
            self.write = write;
            if self.recording() {
                self.written.push((t, write));
            }
        }
        let motor = motor_on(ddr, data);
        if motor != self.motor {
            self.set(motor, self.button, t, inputs);
        }
    }

    /// The edge due at cycle `t` passes the head: whether it reaches FLAG (PLAY held).
    pub fn edge(&mut self, t: i64, inputs: &mut Inputs) -> bool {
        self.seek(self.pos + 1, t, inputs);
        self.button == Button::Play
    }

    /// The canonical bytes (`docs/native.md`, Digest), times relative to cycle `t`.
    pub fn canon(&self, t: i64, out: &mut Vec<u8>) {
        self.hash.put(out);
        (self.pulses.len() as u64).put(out);
        (self.pos as u64).put(out);
        self.until_edge(t).unwrap_or(0).put(out);
        [self.motor, self.write].put(out);
        (self.button as u8).put(out);
    }
}

impl crate::Core {
    /// Insert a tape of `pulses` at its start, every key up; any tape in is ejected.
    pub fn insert_tape(&mut self, pulses: Vec<u32>) {
        let s = &mut self.s;
        s.inputs.set_tape(i64::MAX);
        s.tape = Some(Box::new(Tape::new(pulses, s.port_dir, s.port_data)));
    }

    /// Take the tape out, if one is in.
    pub fn eject_tape(&mut self) -> Option<Box<Tape>> {
        self.s.inputs.set_tape(i64::MAX);
        self.s.tape.take()
    }

    /// Seek at cycle `t`; false without a tape or beyond its end.
    pub fn tape_seek_at(&mut self, pulse: usize, t: i64) -> bool {
        let s = &mut self.s;
        s.tape
            .as_deref_mut()
            .is_some_and(|tape| tape.seek(pulse, t, &mut s.inputs))
    }

    /// Hold `button` (STOP releases the keys) from the machine's cycle on; false without a
    /// tape.
    pub fn tape_button(&mut self, button: Button) -> bool {
        self.tape_button_at(button, self.t)
    }

    /// Hold `button` from cycle `t`; false without a tape.
    pub fn tape_button_at(&mut self, button: Button, t: i64) -> bool {
        let s = &mut self.s;
        match s.tape.as_deref_mut() {
            Some(tape) => {
                tape.press(button, t, &mut s.inputs);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_lines() {
        assert!(motor_on(0x2F, 0x07));
        assert!(!motor_on(0x2F, 0x37));
        assert!(motor_on(0x0F, 0x37));
        assert!(write_level(0x07, 0x00));
        assert!(!write_level(0x2F, 0x37));
        assert!(write_level(0x2F, 0x3F));
    }

    #[test]
    fn edges_follow_motion_only() {
        let mut inputs = Inputs::default();
        let mut t = Tape::new(vec![100, 0, 30], 0x2F, 0x37);
        assert_eq!(t.pulses(), &[100, 1, 30]);
        t.set(t.motor, Button::Play, 10, &mut inputs);
        assert_eq!((inputs.next, t.until_edge(10)), (i64::MAX, Some(100)));
        t.port(0x2F, 0x17, 50, &mut inputs);
        assert_eq!(inputs.next, 150);
        t.port(0x2F, 0x37, 90, &mut inputs);
        assert_eq!((inputs.next, t.until_edge(500)), (i64::MAX, Some(60)));
        t.port(0x2F, 0x17, 1000, &mut inputs);
        assert_eq!(inputs.next, 1060);
        assert!(t.edge(1060, &mut inputs));
        assert_eq!((t.pos, inputs.next), (1, 1061));
        t.set(true, Button::Record, 1061, &mut inputs);
        assert!(!t.edge(1061, &mut inputs));
        assert!(!t.edge(1091, &mut inputs));
        assert_eq!(
            (t.pos, inputs.next, t.until_edge(2000)),
            (3, i64::MAX, None)
        );
    }

    #[test]
    fn writes_are_logged_while_recording() {
        let mut inputs = Inputs::default();
        let mut t = Tape::new(vec![], 0x2F, 0x37);
        t.port(0x2F, 0x3F, 5, &mut inputs);
        t.set(t.motor, Button::Record, 6, &mut inputs);
        t.port(0x2F, 0x37, 7, &mut inputs);
        t.port(0x2F, 0x17, 8, &mut inputs);
        t.port(0x2F, 0x1F, 9, &mut inputs);
        t.port(0x2F, 0x17, 10, &mut inputs);
        assert_eq!(t.written, [(9, true), (10, false)]);
        let mut a = Vec::new();
        t.canon(10, &mut a);
        let mut b = Vec::new();
        t.clone().canon(10, &mut b);
        assert_eq!(a, b);
    }
}
