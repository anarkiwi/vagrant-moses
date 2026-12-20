//! Host inputs on a schedule: keys, joysticks, RESTORE and media controls, each applied at the start of its
//! cycle, before the chips clock it.

use std::collections::VecDeque;

/// One change of the machine's inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// Hold (`down`) or release the key at PA line `row`, PB line `col`.
    Key {
        row: u8,
        col: u8,
        down: bool,
    },
    /// Joystick `port` (1 or 2) holds `bits` (bit 0 up, 1 down, 2 left, 3 right, 4 fire).
    Joy {
        port: u8,
        bits: u8,
    },
    /// Hold or release RESTORE.
    Restore(bool),
    Freeze,
    Tape(crate::tape::Button),
    Seek(usize),
}

/// Pending inputs in cycle order; inputs of one cycle in the order they were scheduled.
#[derive(Clone, Debug)]
pub struct Inputs {
    queue: VecDeque<(i64, Input)>,
    /// The cycle of the first pending input or tape edge, `i64::MAX` with none.
    pub next: i64,
    /// The cycle of the tape's next edge ([`crate::tape`]), `i64::MAX` with none.
    pub tape: i64,
}

impl Default for Inputs {
    fn default() -> Self {
        Inputs {
            queue: VecDeque::new(),
            next: i64::MAX,
            tape: i64::MAX,
        }
    }
}

impl Inputs {
    /// Add `input` at `cycle`, after every input already pending at or before it.
    pub fn schedule(&mut self, cycle: i64, input: Input) {
        let at = self.queue.partition_point(|&(c, _)| c <= cycle);
        self.queue.insert(at, (cycle, input));
        self.refresh();
    }

    fn refresh(&mut self) {
        self.next = self
            .queue
            .front()
            .map_or(i64::MAX, |&(c, _)| c)
            .min(self.tape);
    }

    /// The tape's next edge falls at `cycle` (`i64::MAX`: none).
    pub fn set_tape(&mut self, cycle: i64) {
        self.tape = cycle;
        self.refresh();
    }

    /// Drop every pending input.
    pub fn clear(&mut self) {
        self.queue.clear();
        self.refresh();
    }

    /// The pending inputs in the order they apply.
    pub fn pending(&self) -> impl Iterator<Item = &(i64, Input)> {
        self.queue.iter()
    }

    /// The next input due at or before cycle `t`, removed.
    pub fn pop_due(&mut self, t: i64) -> Option<Input> {
        if self.queue.front()?.0 > t {
            return None;
        }
        let (_, input) = self.queue.pop_front()?;
        self.refresh();
        Some(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs_pop_in_cycle_then_schedule_order() {
        let mut q = Inputs::default();
        q.schedule(20, Input::Restore(true));
        q.schedule(10, Input::Joy { port: 2, bits: 1 });
        q.schedule(20, Input::Restore(false));
        q.schedule(
            10,
            Input::Key {
                row: 1,
                col: 2,
                down: true,
            },
        );
        assert_eq!(q.next, 10);
        assert_eq!(q.pending().count(), 4);
        assert_eq!(q.pop_due(9), None);
        assert_eq!(q.pop_due(10), Some(Input::Joy { port: 2, bits: 1 }));
        assert_eq!(
            q.pop_due(10),
            Some(Input::Key {
                row: 1,
                col: 2,
                down: true
            })
        );
        assert_eq!(q.pop_due(10), None);
        assert_eq!(q.next, 20);
        assert_eq!(q.pop_due(30), Some(Input::Restore(true)));
        assert_eq!(q.pop_due(30), Some(Input::Restore(false)));
        assert_eq!(q.next, i64::MAX);
        q.schedule(5, Input::Restore(true));
        q.clear();
        assert_eq!((q.next, q.pending().count()), (i64::MAX, 0));
        q.set_tape(40);
        q.schedule(50, Input::Restore(true));
        assert_eq!(q.next, 40);
        assert_eq!(q.pop_due(45), None);
        q.set_tape(i64::MAX);
        assert_eq!(q.next, 50);
        q.clear();
        q.set_tape(7);
        assert_eq!(q.next, 7);
    }
}
