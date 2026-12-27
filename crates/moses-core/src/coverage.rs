//! Opcode coverage: the first fetch of each opcode the C64 CPU runs at each PC
//! (`docs/native.md`, Opcode coverage).

/// The first instruction to run a pair of PC and opcode since the recorder was armed or taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct First {
    pub cycle: u64,
    pub pc: u16,
    pub op: u8,
}

pub struct Coverage {
    /// A bit per opcode for each PC.
    seen: Box<[[u64; 4]]>,
    /// In execution order.
    rows: Vec<First>,
    /// The fetch cycle of the instruction decoded and not yet run.
    pub(crate) fetched: Option<u64>,
}

impl Default for Coverage {
    fn default() -> Self {
        Self {
            seen: vec![[0; 4]; 0x10000].into_boxed_slice(),
            rows: Vec::new(),
            fetched: None,
        }
    }
}

impl Coverage {
    /// The instruction `op` at `pc` starts to run on cycle `t`.
    #[inline(always)]
    pub(crate) fn mark(&mut self, pc: u16, op: u8, t: i64) {
        let fetched = self.fetched.take();
        let word = &mut self.seen[pc as usize][op as usize >> 6];
        let bit = 1 << (op & 63);
        if *word & bit == 0 {
            *word |= bit;
            let cycle = fetched.unwrap_or((t - 1) as u64);
            self.rows.push(First { cycle, pc, op });
        }
    }

    pub fn rows(&self) -> &[First] {
        &self.rows
    }

    /// Forget every pair: each is recorded again when it next runs.
    pub fn clear(&mut self) {
        for r in self.rows.drain(..) {
            self.seen[r.pc as usize] = [0; 4];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_is_kept_at_its_first_fetch_until_cleared() {
        let mut c = Coverage::default();
        let first = |cycle, pc, op| First { cycle, pc, op };
        c.fetched = Some(3);
        for (pc, op, t) in [
            (0xFFFF, 0xFF, 9),
            (0, 0x3F, 12),
            (0, 0x40, 14),
            (0, 0x3F, 16),
        ] {
            c.mark(pc, op, t);
        }
        let want = [
            first(3, 0xFFFF, 0xFF),
            first(11, 0, 0x3F),
            first(13, 0, 0x40),
        ];
        assert_eq!(c.rows(), want);
        c.clear();
        assert!(c.rows().is_empty());
        c.mark(0, 0x40, 21);
        assert_eq!(c.rows(), [first(20, 0, 0x40)]);
    }
}
