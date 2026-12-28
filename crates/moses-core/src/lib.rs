//! A cycle-exact C64 over [`jennings_core`]: the 6510 cycle loop, VIC-II, two CIAs, a
//! two-phase scheduler and the banked bus.

pub mod bus;
pub mod calls;
pub mod cart;
pub mod cia;
pub mod copies;
pub mod coverage;
pub mod device;
pub mod digest;
pub mod drive;
pub mod frames;
pub mod iec;
pub mod inputs;
pub mod lines;
pub mod machine;
pub mod profile;
pub mod prog;
pub mod residfp;
pub mod reu;
pub mod sched;
pub mod seg;
pub mod sid;
pub mod smc;
pub mod sys;
pub mod tape;
pub mod trace;
pub mod vic;
pub mod watch;
pub mod wire;
pub mod wp;

pub use calls::Calls;
pub use frames::Frames;
pub use machine::{Config, Core, Layout, Watch};
pub use residfp::Chip;
pub use seg::Segs;
pub use sid::{SidShared, SidState};
pub use smc::Recorder;
pub use sys::{Host, SidDev};
pub use trace::Tracer;
