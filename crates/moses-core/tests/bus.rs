//! The C64 leading a second CPU on the serial bus's wires.

use jennings_core::device::{export, Exported, Model, PartSpec};
use jennings_core::{Core as Lagger, Cpu, CpuCore, FlatMemory, Machine, Wire, Wires};
use moses_core::bus::{Bus, Peer};
use moses_core::iec::{ATN, DATA};
use moses_core::machine::{BRK_LAYOUT, F, R, W};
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

/// `$1800`: bit 0 reads ATN; a write of bit 0 clear pulls DATA low.
#[derive(Clone)]
struct Echo {
    wire: Option<Wire>,
    out: u8,
}

impl Model for Echo {
    const WIRES: bool = true;
    fn attach(&mut self, wire: Option<Wire>) {
        self.wire = wire;
    }
    fn read(&mut self, _a: u16, t: u64, _f: u32) -> u8 {
        self.wire.map_or(1, |w| w.level(ATN, t) as u8)
    }
    fn write(&mut self, _a: u16, v: u8, t: u64, _f: u32) {
        self.out = v;
        if let Some(w) = self.wire {
            w.drive(DATA, v & 1 == 0, t);
        }
    }
    fn canon(&mut self, _p: u32, _t: u64, out: &mut [u8]) {
        out[0] = self.out;
    }
    fn save(&self, out: &mut [u8]) {
        out[0] = self.out;
    }
    fn load(&mut self, s: &[u8]) {
        self.out = s[0];
    }
}

struct Mirror {
    _template: Box<Exported>,
    cpu: Cpu,
    mem: FlatMemory,
    machine: Machine,
}

impl Mirror {
    /// `LDA $1800 ; STA $1800 ; JMP` from `$0300`, after `delay` cycles of `NOP`.
    fn new() -> Self {
        let template = export(
            Echo { wire: None, out: 1 },
            &[PartSpec {
                ranges: vec![(0x1800, 0x1801)],
                canon_len: 1,
                ..PartSpec::default()
            }],
            1,
        );
        // SAFETY: the template lives as long as the machine, in the same struct.
        let machine = unsafe { Machine::new(&[template.device()], &[u64::MAX], 0) }.unwrap();
        let mem = FlatMemory::new();
        for (k, b) in [0xAD, 0x00, 0x18, 0x8D, 0x00, 0x18, 0x4C, 0x00, 0x03]
            .iter()
            .enumerate()
        {
            mem.set_ram(0x0300 + k as u16, *b);
        }
        let mut cpu = Cpu::new();
        cpu.pc = 0x0300;
        Mirror {
            _template: template,
            cpu,
            mem,
            machine,
        }
    }
}

impl Peer for Mirror {
    fn clocks(&self) -> Vec<u64> {
        vec![1_000_000]
    }
    fn connect(&mut self, wires: &Wires, index: u32) {
        self.machine.enter(0);
        wires.connect(index, &mut self.machine);
    }
    fn core(&mut self, index: u32) -> Box<dyn Lagger + '_> {
        Box::new(CpuCore {
            cpu: &mut self.cpu,
            mem: &self.mem,
            machine: Some(&mut self.machine),
            hz: 1_000_000,
            index,
        })
    }
    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// The samples and the cycles each side reached, run in `steps` of `cycles`.
fn run(quantum: u64, steps: &[i64]) -> (Vec<u8>, i64, u64) {
    let mut core = c64(48);
    let mut bus = Bus::new(985_248, vec![Box::new(Mirror::new())], quantum).unwrap();
    let mut h = Quiet;
    let mut limit = core.t;
    for &n in steps {
        limit += n;
        bus.run(&mut core, &mut h, limit);
        assert!(core.start() >= limit && core.boundary());
    }
    let samples = core.s.ram[0x2000..0x2030].to_vec();
    let mirror = bus.peers.len() as u64;
    (samples, core.start(), mirror)
}

#[test]
fn the_peer_answers_atn_on_data_and_the_c64_sees_it() {
    let (samples, _, _) = run(19_656, &[2_000]);
    let first = 1 + samples[1..].iter().position(|v| v & 0x80 == 0).unwrap();
    assert!((17..20).contains(&first), "{samples:02x?}");
    assert!(samples[first..].iter().all(|v| v & 0x80 == 0));
    assert!(samples.iter().all(|v| v & 0x40 != 0));
}

#[test]
fn catching_up_at_every_cycle_or_every_frame_gives_one_timeline() {
    let base = run(1, &[2_000]);
    assert_eq!(run(19_656, &[2_000]), base);
    assert_eq!(run(7, &[300, 1, 699, 1_000]), base);
    assert_eq!(run(19_656, &[1; 2_000]).0, base.0);
}

#[test]
fn without_a_bus_the_c64_reads_its_own_lines() {
    let mut core = c64(4);
    core.run(&mut Quiet, 300);
    assert!(core.s.ram[0x2000..0x2004].iter().all(|&v| v & 0xC0 == 0xC0));
}
