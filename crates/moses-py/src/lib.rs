//! `vagrant_moses._core`: the native cycle-exact C64 for Python.
//!
//! State lives in `UnsafeCell`s behind frozen pyclasses. Every Python entry point holds
//! the GIL; `run` additionally claims the machine for the running thread and releases
//! the GIL, re-acquiring it only to call SID devices, the event sink and the hooks. While
//! it runs, other threads are refused and only a hook (which is handed the core the run
//! loop paused) may touch the machine.

mod drive;
mod lift;
mod tape;
mod watch;

use std::cell::UnsafeCell;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jennings_core::AddrSet;
use moses_core::bus::{Bus, Until};
use moses_core::calls::{Calls, Records, HALT_CYCLES, HALT_JAM};
use moses_core::copies::Copies;
use moses_core::frames::{Frames, EVENT_BYTES, ROW_BYTES, SOURCES};
use moses_core::inputs::Input;
use moses_core::lines::NAMES;
use moses_core::machine::{DA, M_RTS};
use moses_core::prog::{self, Alu, Cond, Op, Prog, Src, STATUSES};
use moses_core::reu::{geometry, REGS, SIZES};
use moses_core::seg::{Segs, EARLY, ENDS, MAX_CAP};
use moses_core::smc::{Budget, STOPS, STOP_JAM, STOP_NONE};
use moses_core::tape::Button;
use moses_core::trace::{Facts, Operand, Operands, Pair, Scan, Tracer};
use moses_core::wp::{self, Stop, Watchpoint, Watchpoints, CHIPS};
use moses_core::{
    device, smc, Config, Core, Host, Layout, Recorder, SidDev, SidShared, SidState, Watch,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pyclass::{PyTraverseError, PyVisit};
use pyo3::sync::PyOnceLock;
use pyo3::types::slice::PySliceIndices;
use pyo3::types::{PyBytes, PyCapsule, PyDict, PyFrozenSet, PyList, PySlice, PyTuple};
use retrochipmap::c64::{NTSC, PAL};

/// `vagrant_moses.inputs`: the input checks and the vectorised beam.
fn inputs_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("vagrant_moses.inputs")
}

/// The named tuple class `name` of `vagrant_moses.machine`.
fn machine_tuple<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("vagrant_moses.machine")?.getattr(name)
}

/// `value` as an `int` (a Python or numpy integer, not a bool or an array).
fn exact_int(value: &Bound<'_, PyAny>) -> Option<i64> {
    let array = value
        .get_type()
        .name()
        .is_ok_and(|n| n.to_str().is_ok_and(|n| n == "ndarray"));
    if array || value.is_instance_of::<pyo3::types::PyBool>() {
        return None;
    }
    value.extract::<i64>().ok()
}

thread_local!(static TOKEN: u8 = const { 0 });

fn token() -> usize {
    TOKEN.with(|t| t as *const u8 as usize)
}

/// Idle (0) or the token of the thread running the machine.
#[derive(Default)]
struct Owner(AtomicUsize);

impl Owner {
    fn check(&self) -> PyResult<()> {
        match self.0.load(Ordering::Acquire) {
            0 => Ok(()),
            t if t == token() => Ok(()),
            _ => Err(PyRuntimeError::new_err(
                "the machine is running on another thread",
            )),
        }
    }

    fn here(&self) -> bool {
        self.0.load(Ordering::Acquire) == token()
    }

    fn claim(&self) -> PyResult<Claim<'_>> {
        self.0
            .compare_exchange(0, token(), Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Claim(self))
            .map_err(|_| PyRuntimeError::new_err("the machine is already running"))
    }
}

struct Claim<'a>(&'a Owner);

/// A machine's claim and its `NativeSid`s', released SIDs first.
struct Claims<'a> {
    _sids: Vec<Claim<'a>>,
    _machine: Claim<'a>,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0 .0.store(0, Ordering::Release);
    }
}

/// `*mut Core` the detached closure may carry (the claim keeps it exclusive).
struct CorePtr(*mut Core);
// SAFETY: the pointee outlives the detached run, which the caller joins.
unsafe impl Send for CorePtr {}

/// The machine's bus, moved into a detached run as [`CorePtr`] is.
struct BusPtr(*mut Option<moses_core::bus::Bus>);
// SAFETY: as for `CorePtr`.
unsafe impl Send for BusPtr {}

#[derive(Default)]
struct Hooks {
    trap: Option<Py<PyAny>>,
    decode: Option<Py<PyAny>>,
    port: Option<Py<PyAny>>,
}

impl Hooks {
    fn clone_ref(&self, py: Python<'_>) -> Hooks {
        let c = |h: &Option<Py<PyAny>>| h.as_ref().map(|c| c.clone_ref(py));
        Hooks {
            trap: c(&self.trap),
            decode: c(&self.decode),
            port: c(&self.port),
        }
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.trap)?;
        visit.call(&self.decode)?;
        visit.call(&self.port)
    }
}

/// Singleton for "watch every address".
#[pyclass(module = "vagrant_moses._core", name = "WatchAll", frozen)]
struct WatchAll;

#[pymethods]
impl WatchAll {
    fn __contains__(&self, _addr: i64) -> bool {
        true
    }

    fn __repr__(&self) -> &'static str {
        "WATCH_ALL"
    }
}

static WATCH_ALL: PyOnceLock<Py<WatchAll>> = PyOnceLock::new();

fn watch_all(py: Python<'_>) -> PyResult<&Py<WatchAll>> {
    WATCH_ALL.get_or_try_init(py, || Py::new(py, WatchAll))
}

/// The Python side of a run: devices, sink and hooks, called with the GIL re-acquired.
struct PyHost<'a> {
    lift: Option<lift::Step>,
    devs: &'a [HostDev],
    sink: Option<&'a Py<PyAny>>,
    on_io: Option<&'a Py<PyAny>>,
    hooks: Hooks,
    me: Option<Py<Machine>>,
    active: &'a AtomicPtr<Core>,
    err: Option<PyErr>,
}

/// A SID base's Python side: a device with `read`/`write`, or a `NativeSid`'s `on_read`.
struct HostDev {
    obj: Py<PyAny>,
    on_read: bool,
}

impl<'a> PyHost<'a> {
    /// A host with the devices `devs` and no sink, `on_io` or hooks.
    fn new(devs: &'a [HostDev], active: &'a AtomicPtr<Core>) -> Self {
        PyHost {
            lift: None,
            devs,
            sink: None,
            on_io: None,
            hooks: Hooks::default(),
            me: None,
            active,
            err: None,
        }
    }

    fn fail(&mut self, e: PyErr) {
        self.err.get_or_insert(e);
    }

    /// Call the hook `pick` chooses with the machine, `core` the one it may touch.
    fn hook(&mut self, core: &mut Core, pick: fn(&Hooks) -> &Option<Py<PyAny>>) -> bool {
        let cb = Python::attach(|py| pick(&self.hooks).as_ref().map(|c| c.clone_ref(py)));
        let (Some(cb), Some(me)) = (cb, self.me.as_ref()) else {
            return false;
        };
        if self.err.is_some() {
            return false;
        }
        self.active.store(core, Ordering::Release);
        let r = Python::attach(|py| {
            cb.call1(py, (me.clone_ref(py),))
                .and_then(|v| v.is_truthy(py))
        });
        self.active.store(ptr::null_mut(), Ordering::Release);
        r.unwrap_or_else(|e| {
            self.fail(e);
            false
        })
    }
}

impl Host for PyHost<'_> {
    fn execute(&mut self, cpu: &mut jennings_core::Cpu, s: &mut moses_core::sys::Sys) {
        let step = self.lift;
        let mut bus = moses_core::sys::BusRef { s, h: self };
        if let Some(step) = step {
            if let Err(e) = lift::execute(step, cpu, &mut bus) {
                self.fail(e);
            }
        } else {
            cpu.step(&mut bus);
        }
    }

    fn sid_read(&mut self, dev: usize, cycle: i64, reg: u8) -> u8 {
        if self.err.is_some() {
            return 0;
        }
        let r = Python::attach(|py| {
            let d = &self.devs[dev];
            if d.on_read {
                d.obj.call1(py, (cycle, reg))
            } else {
                d.obj.call_method1(py, "read", (cycle, reg))
            }
            .and_then(|v| v.extract::<i64>(py))
        });
        r.map(|v| v as u8).unwrap_or_else(|e| {
            self.fail(e);
            0
        })
    }

    fn sid_write(&mut self, dev: usize, cycle: i64, reg: u8, value: u8) {
        if self.err.is_some() {
            return;
        }
        if let Err(e) = Python::attach(|py| {
            self.devs[dev]
                .obj
                .call_method1(py, "write", (cycle, reg, value))
                .map(drop)
        }) {
            self.fail(e);
        }
    }

    fn event(&mut self, cycle: i64, name: u8) {
        let (Some(sink), None) = (self.sink, &self.err) else {
            return;
        };
        if let Err(e) = Python::attach(|py| sink.call1(py, (cycle, NAMES[name as usize])).map(drop))
        {
            self.fail(e);
        }
    }

    fn io(&mut self, addr: u16, value: u8, write: bool) {
        let (Some(cb), None) = (self.on_io, &self.err) else {
            return;
        };
        if let Err(e) = Python::attach(|py| cb.call1(py, (addr, value, write)).map(drop)) {
            self.fail(e);
        }
    }

    fn trap(&mut self, core: &mut Core) -> bool {
        self.hook(core, |h| &h.trap)
    }

    fn decode(&mut self, core: &mut Core) {
        self.hook(core, |h| &h.decode);
    }

    fn port_write(&mut self, core: &mut Core) {
        self.hook(core, |h| &h.port);
    }

    fn failed(&self) -> bool {
        self.err.is_some()
    }
}

fn positive_frames(frame_cycles: i64) -> PyResult<()> {
    if frame_cycles <= 0 {
        return Err(PyValueError::new_err("frame_cycles must be positive"));
    }
    Ok(())
}

fn address(v: i64) -> PyResult<u16> {
    u16::try_from(v).map_err(|_| PyValueError::new_err("an address must be in range(0, 0x10000)"))
}

fn byte(v: i64) -> PyResult<u8> {
    u8::try_from(v).map_err(|_| PyValueError::new_err("byte must be in range(0, 256)"))
}

/// A watchpoint as `Machine.watchpoint` takes it.
#[allow(clippy::too_many_arguments)]
fn watchpoint_of(
    lo: i64,
    hi: i64,
    kind: &str,
    value: Option<i64>,
    mask: i64,
    changed: bool,
    dummy: bool,
) -> PyResult<Watchpoint> {
    let (lo, hi) = (address(lo)?, address(hi)?);
    if lo > hi {
        return Err(PyValueError::new_err("the watched range is empty"));
    }
    let (read, write) = match kind {
        "r" => (true, false),
        "w" => (false, true),
        "rw" => (true, true),
        _ => {
            return Err(PyValueError::new_err(format!(
                "kind must be 'r', 'w' or 'rw', got {kind:?}"
            )))
        }
    };
    Ok(Watchpoint {
        id: 0,
        lo,
        hi,
        read,
        write,
        value: value.map(byte).transpose()?,
        mask: byte(mask)?,
        changed,
        dummy,
    })
}

/// `wps`' watchpoints, oldest first, as `vagrant_moses.machine.Watchpoint`.
fn watchpoints_out<'py>(
    py: Python<'py>,
    wps: Option<&Watchpoints>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let cls = machine_tuple(py, "Watchpoint")?;
    let Some(wps) = wps else {
        return Ok(Vec::new());
    };
    wps.list()
        .iter()
        .map(|w| {
            let kind = match (w.read, w.write) {
                (true, true) => "rw",
                (true, false) => "r",
                _ => "w",
            };
            cls.call1((w.id, w.lo, w.hi, kind, w.value, w.mask, w.changed, w.dummy))
        })
        .collect()
}

/// `wps`' breakpoints, oldest first, as `vagrant_moses.machine.Breakpoint`.
fn breakpoints_out<'py>(
    py: Python<'py>,
    wps: Option<&Watchpoints>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let cls = machine_tuple(py, "Breakpoint")?;
    let Some(wps) = wps else {
        return Ok(Vec::new());
    };
    wps.breaks()
        .iter()
        .map(|b| cls.call1((b.id, b.addr)))
        .collect()
}

/// `stop` as a `vagrant_moses.machine.Stop`: the C64's (`unit` None) or drive `unit`'s,
/// its chip named from that CPU's chips.
fn banked(py: Python<'_>, bank: Option<u16>) -> PyResult<Bound<'_, PyDict>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("bank", bank)?;
    Ok(kwargs)
}

/// `stop` as a `vagrant_moses.machine.Stop`; `bank` is the cartridge bank a breakpoint's pc
/// lies in.
fn stop_out<'py>(
    py: Python<'py>,
    stop: Stop,
    unit: Option<u8>,
    bank: Option<u16>,
) -> PyResult<Bound<'py, PyAny>> {
    let cls = machine_tuple(py, "Stop")?;
    match stop {
        Stop::Watch(h) => {
            let targets = PyTuple::new(py, &h.targets)?;
            let chips: &[&str] = match unit {
                None => &CHIPS,
                Some(_) => &moses_core::drive::CHIPS,
            };
            let args = (
                "watch",
                h.pc,
                h.addr,
                h.value,
                h.old,
                h.target(),
                h.cycle,
                h.dummy,
                targets,
                h.write(),
                chips[h.chip as usize],
                unit,
            );
            cls.call(args, Some(&banked(py, h.bank)?))
        }
        Stop::Break { pc, cycle } | Stop::Step { pc, cycle, .. } => {
            let reason = match stop {
                Stop::Step { entered: true, .. } => "interrupt",
                Stop::Step { .. } => "step",
                _ => "break",
            };
            let none = || None::<u8>;
            let args = (
                reason,
                pc,
                None::<u16>,
                none(),
                none(),
                None::<u32>,
                cycle,
                false,
                PyTuple::empty(py),
                false,
                None::<&str>,
                unit,
            );
            cls.call(args, Some(&banked(py, bank)?))
        }
    }
}

fn octets(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        return buf.to_vec(obj.py());
    }
    obj.try_iter()?
        .map(|v| v.and_then(|v| v.extract::<i64>()).and_then(byte))
        .collect()
}

/// A per-opcode table of 256 little-endian `u16`.
fn table16(obj: &Bound<'_, PyAny>) -> PyResult<[u16; 256]> {
    let raw = octets(obj)?;
    if raw.len() != 512 {
        return Err(PyValueError::new_err("an opcode table is 256 u16"));
    }
    let mut t = [0u16; 256];
    for (d, c) in t.iter_mut().zip(raw.as_chunks::<2>().0) {
        *d = u16::from_le_bytes(*c);
    }
    Ok(t)
}

fn image(data: &[u8]) -> PyResult<Box<[u8; 0x10000]>> {
    <Box<[u8; 0x10000]>>::try_from(data.to_vec().into_boxed_slice())
        .map_err(|_| PyValueError::new_err("a ROM or RAM image is 65536 bytes"))
}

fn layout(item: &Bound<'_, PyAny>) -> PyResult<Layout> {
    type Raw = (Vec<u8>, i32, bool, u8, i32, Option<(u8, bool)>);
    let (ents, exec_at, rmw, mode, base, branch): Raw = item.extract()?;
    if mode > M_RTS || ents.iter().any(|&k| k > DA) {
        return Err(PyValueError::new_err("unknown layout mode or cycle kind"));
    }
    Ok(Layout {
        ents,
        exec_at,
        rmw,
        mode,
        base,
        branch,
    })
}

/// The cycle-exact C64 (`vagrant_moses.machine.Machine`) running natively.
#[pyclass(module = "vagrant_moses._core", name = "Machine", frozen, subclass)]
pub struct Machine {
    core: UnsafeCell<Box<Core>>,
    devs: Vec<HostDev>,
    logged: Vec<Py<NativeSid>>,
    sids: Py<PyDict>,
    sink: Option<Py<PyAny>>,
    on_io: Option<Py<PyAny>>,
    hooks: UnsafeCell<Hooks>,
    owner: Owner,
    active: AtomicPtr<Core>,
    ntsc: bool,
    views: Mutex<[Option<Py<Memory>>; 6]>,
    /// The serial bus and the drives on it, once one is attached.
    bus: UnsafeCell<Option<moses_core::bus::Bus>>,
    /// The serial bus's rise time in microseconds, as f64 bits.
    bus_rise: std::sync::atomic::AtomicU64,
    /// The unit number of each drive on the bus, in core order.
    units: UnsafeCell<Vec<u8>>,
}

// SAFETY: every access holds the GIL; while a run is detached, `owner` refuses all threads
// but the runner's, whose hooks reach the core only through `active`.
unsafe impl Sync for Machine {}

impl Machine {
    #[allow(clippy::mut_from_ref)]
    fn core(&self) -> PyResult<&mut Core> {
        self.owner.check()?;
        if self.owner.here() {
            let p = self.active.load(Ordering::Acquire);
            if p.is_null() {
                return Err(PyRuntimeError::new_err("the machine is running"));
            }
            // SAFETY: a hook is running and `p` is the core the run loop handed it.
            return Ok(unsafe { &mut *p });
        }
        // SAFETY: idle machine, GIL held.
        Ok(unsafe { &mut **self.core.get() })
    }

    /// Claim the machine and its `NativeSid`s for this thread.
    fn claim(&self) -> PyResult<Claims<'_>> {
        let machine = self.owner.claim()?;
        let sids = self
            .logged
            .iter()
            .map(|sid| sid.get().owner.claim())
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Claims {
            _sids: sids,
            _machine: machine,
        })
    }

    #[allow(clippy::mut_from_ref)]
    fn hooks(&self) -> &mut Hooks {
        // SAFETY: GIL held; callers never hold two borrows at once.
        unsafe { &mut *self.hooks.get() }
    }

    /// The one view of memory `which` (0 RAM, 1 colour RAM, 2-4 BASIC/CHARGEN/KERNAL, 5 REU).
    fn view(slf: &Bound<'_, Self>, which: u8) -> PyResult<Py<Memory>> {
        let py = slf.py();
        let views = &slf.get().views;
        if let Some(v) = &views.lock().unwrap()[which as usize] {
            return Ok(v.clone_ref(py));
        }
        let v = Py::new(
            py,
            Memory {
                machine: slf.clone().unbind(),
                which,
            },
        )?;
        let mut views = views.lock().unwrap();
        Ok(views[which as usize].get_or_insert(v).clone_ref(py))
    }

    fn host(&self) -> PyHost<'_> {
        PyHost {
            sink: self.sink.as_ref(),
            on_io: self.on_io.as_ref(),
            ..PyHost::new(&self.devs, &self.active)
        }
    }

    fn rec<'a>(&self, core: &'a mut Core) -> PyResult<&'a mut Recorder> {
        core.s
            .rec
            .as_deref_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the SMC recorder is not armed"))
    }

    /// The recorder, with the writes made since the last decode attributed.
    fn settled<'a>(&self, core: &'a mut Core) -> PyResult<&'a mut Recorder> {
        let t = core.t;
        let mut r = core
            .s
            .rec
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("the SMC recorder is not armed"))?;
        r.settle(&core.s, t);
        Ok(core.s.rec.insert(r))
    }

    fn scan<'a>(&self, core: &'a mut Core) -> PyResult<&'a mut Scan> {
        self.rec(core)?
            .scan
            .as_deref_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the scan is not armed"))
    }

    fn calls<'a>(&self, core: &'a mut Core) -> PyResult<&'a mut Calls> {
        self.rec(core)?
            .calls
            .as_deref_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the call queue is not armed"))
    }

    fn frames<'a>(&self, core: &'a mut Core) -> PyResult<&'a mut Frames> {
        self.rec(core)?
            .frames
            .as_deref_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the frame recorder is not armed"))
    }

    fn tracer<'a>(&self, core: &'a mut Core) -> PyResult<&'a mut Tracer> {
        self.rec(core)?
            .tracer
            .as_deref_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the trace is not armed"))
    }

    /// A Python machine around `core`, a bare fork of this one: Python SID devices shared,
    /// each `NativeSid` wrapped around the fork's copy.
    fn adopt(slf: &Bound<'_, Self>, core: Core) -> PyResult<Py<Machine>> {
        let py = slf.py();
        let me = slf.get();
        let sids = PyDict::new(py);
        let mut logged: Vec<Py<NativeSid>> = Vec::new();
        for (base, dev) in &core.s.sids {
            let old = me.sids.bind(py).get_item(base)?;
            let old = old.ok_or_else(|| PyRuntimeError::new_err("SID base not found"))?;
            let new = match dev {
                SidDev::Logged(state, _) => {
                    let sid = old.cast::<NativeSid>()?.get();
                    let n = Py::new(
                        py,
                        NativeSid {
                            shared: Arc::clone(state),
                            on_read: sid.on_read.clone_ref(py),
                            owner: Owner::default(),
                            model: sid.model.clone(),
                        },
                    )?;
                    logged.push(n.clone_ref(py));
                    n.into_any()
                }
                SidDev::Host(_) => old.unbind(),
            };
            sids.set_item(base, new)?;
        }
        let devs = me
            .devs
            .iter()
            .map(|d| HostDev {
                obj: d.obj.clone_ref(py),
                on_read: d.on_read,
            })
            .collect();
        let m = Machine::with(core, devs, logged, sids.unbind(), None, None, me.ntsc);
        Py::new(py, m)
    }

    /// An idle machine around `core` with no hooks or views yet.
    fn with(
        core: Core,
        devs: Vec<HostDev>,
        logged: Vec<Py<NativeSid>>,
        sids: Py<PyDict>,
        sink: Option<Py<PyAny>>,
        on_io: Option<Py<PyAny>>,
        ntsc: bool,
    ) -> Machine {
        Machine {
            core: UnsafeCell::new(Box::new(core)),
            devs,
            logged,
            sids,
            sink,
            on_io,
            hooks: UnsafeCell::new(Hooks::default()),
            owner: Owner::default(),
            active: AtomicPtr::new(ptr::null_mut()),
            ntsc,
            views: Default::default(),
            bus: UnsafeCell::new(None),
            bus_rise: std::sync::atomic::AtomicU64::new(0),
            units: UnsafeCell::new(Vec::new()),
        }
    }

    /// `f` of the core and the serial bus, if any: without one, as `core` allows; with one,
    /// only while the machine is idle, as no run then holds the bus.
    fn with_bus<T>(&self, f: impl FnOnce(&Core, Option<&mut Bus>) -> T) -> PyResult<T> {
        // SAFETY: read under the GIL; only an attach, under its claim, changes it.
        if unsafe { &*self.bus.get() }.is_none() {
            return Ok(f(self.core()?, None));
        }
        let _claims = self.claim()?;
        // SAFETY: claimed above, so no run or hook holds the core or the bus.
        let (core, bus) = unsafe { (&**self.core.get(), &mut *self.bus.get()) };
        Ok(f(core, bus.as_mut()))
    }

    /// The drive attached as `unit`, while no run holds the bus.
    #[allow(clippy::mut_from_ref)]
    fn attached(&self, unit: u8) -> PyResult<&mut moses_core::drive::Drive> {
        self.core()?;
        // SAFETY: `core` refuses while a run holds the machine; reached under the GIL.
        let (bus, units) = unsafe { (&mut *self.bus.get(), &*self.units.get()) };
        let i = units
            .iter()
            .position(|&u| u == unit)
            .ok_or_else(|| PyValueError::new_err(format!("no drive {unit}")))?;
        let peer = bus.as_mut().expect("units are on the bus").peers[i].as_any();
        Ok(peer.downcast_mut().expect("a drive"))
    }

    /// The drive attached as `unit`, for setting its stops: refused from a hook, as the
    /// run holding the bus fences on the stops set when it started.
    fn stopping(&self, unit: u8) -> PyResult<&mut moses_core::drive::Drive> {
        if self.owner.here() {
            return Err(PyRuntimeError::new_err("the machine is running"));
        }
        self.attached(unit)
    }

    /// Run the C64 and its drives as `run_until_lines` does, until a line of `mask` changes
    /// or the C64's next instruction starts on or after `limit` (`None`: no limit).
    fn run_bus(slf: &Bound<'_, Self>, mask: Option<u32>, limit: Option<i64>) -> PyResult<Until> {
        let me = slf.get();
        let py = slf.py();
        // SAFETY: read under the GIL; only an attach, under its claim, changes it.
        if unsafe { &*me.bus.get() }.is_none() {
            return Err(PyValueError::new_err("no drive is attached"));
        }
        let _claims = me.claim()?;
        let mut host = me.host();
        host.me = Some(slf.clone().unbind());
        host.hooks = me.hooks().clone_ref(py);
        // SAFETY: claimed above; the claim is dropped only after the run returns.
        let core = CorePtr(unsafe { &mut **me.core.get() });
        // SAFETY: as for the core.
        let bus = BusPtr(unsafe { &mut *me.bus.get() });
        let (why, err) = py.detach(|| {
            let (core, bus) = (core, bus);
            // SAFETY: as above; the pointees outlive this closure.
            let (core, bus) = unsafe { (&mut *core.0, &mut *bus.0) };
            let bus = bus.as_mut().expect("a bus");
            let limit = limit.unwrap_or(i64::MAX);
            let why = if let Some(lines) = mask {
                bus.run_until(core, &mut host, lines, limit)
            } else if core.reset_pending() && limit == core.t + 1 {
                core.run_boundary(&mut host, limit);
                Until::Limit
            } else {
                // Drive deadlines use the decode clock, one cycle after opcode fetch.
                bus.run_until(core, &mut host, 0, limit.saturating_sub(1))
            };
            (why, host.err.take())
        });
        err.map_or(Ok(why), Err)
    }

    /// The hook a port write dispatches to, once the write is made.
    fn port_hook(slf: &Bound<'_, Self>, core: &mut Core) -> PyResult<()> {
        if !std::mem::take(&mut core.s.port_dirty) || !core.armed || !core.port_set {
            return Ok(());
        }
        let cb = slf
            .get()
            .hooks()
            .port
            .as_ref()
            .map(|c| c.clone_ref(slf.py()));
        match cb {
            Some(cb) => cb.call1(slf.py(), (slf,)).map(drop),
            None => Ok(()),
        }
    }
}

#[pymethods]
impl Machine {
    #[new]
    #[pyo3(signature = (ntsc, sids, cia_new, on_event, layouts, ram, roms, lines, cycles_per_line, reu=None, on_io=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ntsc: bool,
        sids: Bound<'_, PyDict>,
        cia_new: bool,
        on_event: Option<Py<PyAny>>,
        layouts: &Bound<'_, PyAny>,
        ram: &[u8],
        roms: (Vec<u8>, Vec<u8>, Vec<u8>),
        lines: i32,
        cycles_per_line: i32,
        reu: Option<u32>,
        on_io: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if let Some(kb) = reu.filter(|&kb| geometry(kb).is_none()) {
            return Err(PyValueError::new_err(format!(
                "REU size must be one of {SIZES:?} KiB, got {kb}"
            )));
        }
        let mut devs = Vec::new();
        let mut map = Vec::new();
        let mut logged = Vec::new();
        for (k, v) in sids.iter() {
            let base = k.extract::<u32>()?;
            if let Ok(sid) = v.cast::<NativeSid>() {
                let sid = sid.clone();
                map.push((base, SidDev::Logged(sid.get().shared.clone(), devs.len())));
                devs.push(HostDev {
                    obj: sid.get().on_read.clone_ref(sid.py()),
                    on_read: true,
                });
                logged.push(sid.unbind());
            } else {
                map.push((base, SidDev::Host(devs.len())));
                devs.push(HostDev {
                    obj: v.unbind(),
                    on_read: false,
                });
            }
        }
        let layouts = layouts
            .try_iter()?
            .map(|l| l.and_then(|l| layout(&l)))
            .collect::<PyResult<Vec<_>>>()?;
        let cfg = Config {
            ntsc,
            cia_new,
            ram: image(ram)?,
            roms: [image(&roms.0)?, image(&roms.1)?, image(&roms.2)?],
            layouts,
            sids: map,
            custom_sink: on_event.is_some(),
            lines,
            cycles_per_line,
            reu,
        };
        Ok(Machine::with(
            Core::new(cfg),
            devs,
            logged,
            sids.unbind(),
            on_event,
            on_io,
            ntsc,
        ))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for d in &self.devs {
            visit.call(&d.obj)?;
        }
        for sid in &self.logged {
            visit.call(sid)?;
        }
        visit.call(&self.sids)?;
        visit.call(&self.sink)?;
        visit.call(&self.on_io)?;
        // SAFETY: the GIL is held and no hook is being installed.
        unsafe { &*self.hooks.get() }.traverse(&visit)?;
        // A view being created holds the lock and is counted as an outside reference.
        if let Ok(views) = self.views.try_lock() {
            for v in views.iter() {
                visit.call(v)?;
            }
        }
        Ok(())
    }

    /// Drop the hooks and the views, which hold the machine: the cycles through it.
    fn __clear__(&self) {
        *self.hooks() = Hooks::default();
        let views = std::mem::take(&mut *self.views.lock().unwrap());
        drop(views);
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn WATCH_ALL(py: Python<'_>) -> PyResult<Py<WatchAll>> {
        Ok(watch_all(py)?.clone_ref(py))
    }

    #[getter]
    fn ntsc(&self) -> bool {
        self.ntsc
    }

    #[getter]
    fn sids<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.sids.bind(py).clone()
    }

    #[getter]
    fn t(&self) -> PyResult<i64> {
        Ok(self.core()?.t)
    }

    #[getter]
    fn cycle(&self) -> PyResult<i64> {
        Ok(self.core()?.t)
    }

    #[getter]
    fn jammed(&self) -> PyResult<bool> {
        Ok(self.core()?.jammed)
    }

    /// Whether the host moved `mpu.pc` since the CPU stopped at a decode: the next run decodes
    /// again there first.
    fn moved(&self) -> PyResult<bool> {
        Ok(self.core()?.moved())
    }

    /// A 16-byte digest of the machine's whole state, the cycle aside, its drives and bus
    /// included (docs/native.md, Digest).
    fn digest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let d = self.with_bus(moses_core::digest::digest)?;
        Ok(PyBytes::new(py, &d.to_le_bytes()))
    }

    /// Save a native continuation from an isolated fork, whose SID chips the machine has
    /// clocked already.
    fn state_bytes<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyBytes>> {
        slf.get().core()?.s.clock_sids();
        let fork = Self::clone(slf)?;
        let m = fork.get();
        // SAFETY: the unpublished clone is owned exclusively here.
        let data = unsafe {
            moses_core::machine::checkpoint::save(&mut *m.core.get(), (*m.bus.get()).as_mut())
        }
        .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(slf.py(), &data))
    }

    /// Restore trusted state on a new machine with the same hardware and ROMs.
    fn restored(slf: &Bound<'_, Self>, data: &[u8]) -> PyResult<Py<Machine>> {
        let fork = Self::clone(slf)?;
        let m = fork.get();
        // SAFETY: the unpublished clone is owned exclusively here.
        unsafe {
            moses_core::machine::checkpoint::load(&mut *m.core.get(), (*m.bus.get()).as_mut(), data)
        }
        .map_err(PyValueError::new_err)?;
        Ok(fork)
    }

    /// The canonical bytes `digest` hashes (docs/native.md, Digest).
    fn canonical_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = Vec::new();
        self.with_bus(|core, bus| moses_core::digest::canonical(core, bus, &mut out))?;
        Ok(PyBytes::new(py, &out))
    }

    /// The digest of `data` as `digest` hashes canonical bytes: 16 bytes, little-endian.
    #[staticmethod]
    fn digest_bytes<'py>(py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &moses_core::digest::hash(data).to_le_bytes())
    }

    #[getter]
    fn armed(&self) -> PyResult<bool> {
        Ok(self.core()?.armed)
    }

    #[getter]
    fn stop(&self) -> PyResult<bool> {
        Ok(self.core()?.stop)
    }

    #[setter]
    fn set_stop(&self, v: bool) -> PyResult<()> {
        self.core()?.stop = v;
        Ok(())
    }

    #[getter]
    fn port_data(&self) -> PyResult<u8> {
        Ok(self.core()?.s.port_data)
    }

    #[getter]
    fn port_dir(&self) -> PyResult<u8> {
        Ok(self.core()?.s.port_dir)
    }

    #[getter]
    fn io(&self) -> PyResult<bool> {
        Ok(self.core()?.s.io)
    }

    #[getter]
    fn bits(&self) -> PyResult<i32> {
        Ok(self.core()?.s.bits)
    }

    #[getter]
    fn events(&self) -> PyResult<Vec<(i64, &'static str)>> {
        Ok(self
            .core()?
            .s
            .events
            .iter()
            .map(|&(c, n)| (c, NAMES[n as usize]))
            .collect())
    }

    /// Forget the events collected so far.
    fn clear_events(&self) -> PyResult<()> {
        self.core()?.s.events.clear();
        Ok(())
    }

    #[getter]
    fn ram(slf: &Bound<'_, Self>) -> PyResult<Py<Memory>> {
        Self::view(slf, 0)
    }

    #[getter]
    fn colour(slf: &Bound<'_, Self>) -> PyResult<Py<Memory>> {
        Self::view(slf, 1)
    }

    /// The sixteen pages as the CPU maps them: RAM, a ROM image, or `None` for I/O and the
    /// cartridge's pages (`cart_state`).
    #[getter]
    fn pages(slf: &Bound<'_, Self>) -> PyResult<Vec<Option<Py<Memory>>>> {
        let map = slf.get().core()?.s.map;
        map.iter()
            .map(|&k| match k {
                moses_core::sys::IO | moses_core::cart::CART.. => Ok(None),
                k => Self::view(slf, if k == 0 { 0 } else { k + 1 }).map(Some),
            })
            .collect()
    }

    /// The REU at `$DF00`, or `None`.
    #[getter]
    fn reu(slf: &Bound<'_, Self>) -> PyResult<Option<Reu>> {
        Ok(slf.get().core()?.s.reu.as_ref().map(|_| Reu {
            machine: slf.clone().unbind(),
        }))
    }

    #[getter]
    fn mpu(slf: &Bound<'_, Self>) -> Registers {
        Registers {
            machine: slf.clone().unbind(),
        }
    }

    #[getter]
    fn vic(slf: &Bound<'_, Self>) -> Chip {
        Chip {
            machine: slf.clone().unbind(),
            which: 0,
        }
    }

    #[getter]
    fn cia1(slf: &Bound<'_, Self>) -> Chip {
        Chip {
            machine: slf.clone().unbind(),
            which: 1,
        }
    }

    #[getter]
    fn cia2(slf: &Bound<'_, Self>) -> Chip {
        Chip {
            machine: slf.clone().unbind(),
            which: 2,
        }
    }

    /// CIA 1's keyboard matrix: byte `row` (PA line) has bit `col` (PB line) set per key held.
    #[getter]
    fn keymatrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.core()?.s.cia[0].keys))
    }

    #[setter]
    fn set_keymatrix(&self, rows: &Bound<'_, PyAny>) -> PyResult<()> {
        let rows: [u8; 8] = octets(rows)?
            .try_into()
            .map_err(|_| PyValueError::new_err("the keyboard matrix has 8 rows"))?;
        self.core()?.s.cia[0].keys = rows;
        Ok(())
    }

    /// Hold (`down`) or release the key at PA line `row`, PB line `col`.
    fn set_key(&self, row: i64, col: i64, down: bool) -> PyResult<()> {
        if !(0..8).contains(&row) || !(0..8).contains(&col) {
            return Err(PyValueError::new_err(format!(
                "key ({row}, {col}) is off the matrix"
            )));
        }
        prog::key(self.core()?, row as u8, col as u8, down);
        Ok(())
    }

    fn _monitor_tap(&self, keys: [u8; 8], observed: bool) -> PyResult<()> {
        self.core()?.s.cia[0].monitor_tap(keys, observed);
        Ok(())
    }

    fn _monitor_reads(&self) -> PyResult<(u32, u32, bool)> {
        Ok(self.core()?.s.cia[0].monitor_reads())
    }

    /// Release every key.
    fn release_all(&self) -> PyResult<()> {
        self.core()?.s.cia[0].keys = [0; 8];
        Ok(())
    }

    /// The held bits of joystick ports 1 and 2.
    #[getter]
    fn joystick(&self) -> PyResult<(u8, u8)> {
        let joy = self.core()?.s.cia[0].joy;
        Ok((joy[0], joy[1]))
    }

    /// Joystick `port` (1 or 2) holds `bits`: bit 0 up, 1 down, 2 left, 3 right, 4 fire.
    fn set_joystick(&self, py: Python<'_>, port: i64, bits: i64) -> PyResult<()> {
        inputs_module(py)?
            .getattr("check_joystick")?
            .call1((port, bits))?;
        self.core()?.s.cia[0].joy[(port == 2) as usize] = bits as u8;
        Ok(())
    }

    /// Press (`down`) or release RESTORE now.
    fn set_restore(&self, down: bool) -> PyResult<()> {
        let core = self.core()?;
        core.input(Input::Restore(down), core.t);
        let mut host = self.host();
        core.s.flush(&mut host);
        host.err.map_or(Ok(()), Err)
    }

    /// The pending scheduled inputs in the order they apply.
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        self.core()?
            .s
            .inputs
            .pending()
            .map(|&(cycle, input)| match input {
                Input::Key { row, col, down } => (cycle, "key", row, col, down).into_pyobject(py),
                Input::Joy { port, bits } => (cycle, "joy", port, bits).into_pyobject(py),
                Input::Freeze => (cycle, "freeze").into_pyobject(py),
                Input::Tape(button) => (cycle, "tape", tape::name(button)).into_pyobject(py),
                Input::Seek(pulse) => (cycle, "tape", "seek", pulse).into_pyobject(py),
                Input::Restore(down) => (cycle, "restore", down).into_pyobject(py),
            })
            .collect()
    }

    /// Apply each `(cycle, kind, *args)` at the start of its cycle; inputs of one cycle
    /// apply in the order scheduled, a cycle already begun at the next.
    fn schedule_inputs(&self, py: Python<'_>, events: &Bound<'_, PyAny>) -> PyResult<()> {
        let events = inputs_module(py)?.getattr("normalise")?.call1((events,))?;
        let mut parsed = Vec::new();
        for ev in events.try_iter()? {
            let ev = ev?;
            let ev = ev.cast::<PyTuple>()?;
            let cycle: i64 = ev.get_item(0)?.extract()?;
            let kind: String = ev.get_item(1)?.extract()?;
            let input = match kind.as_str() {
                "key" => Input::Key {
                    row: ev.get_item(2)?.extract()?,
                    col: ev.get_item(3)?.extract()?,
                    down: ev.get_item(4)?.extract()?,
                },
                "joy" => Input::Joy {
                    port: ev.get_item(2)?.extract()?,
                    bits: ev.get_item(3)?.extract()?,
                },
                "restore" => Input::Restore(ev.get_item(2)?.extract()?),
                "freeze" => Input::Freeze,
                "tape" => match ev.get_item(2)?.extract::<String>()?.as_str() {
                    "play" => Input::Tape(Button::Play),
                    "record" => Input::Tape(Button::Record),
                    "stop" => Input::Tape(Button::Stop),
                    "rewind" => Input::Tape(Button::Rewind),
                    "forward" => Input::Tape(Button::Forward),
                    "seek" => Input::Seek(ev.get_item(3)?.extract()?),
                    _ => return Err(PyValueError::new_err("unknown tape control")),
                },
                _ => return Err(PyValueError::new_err("unknown input kind")),
            };
            parsed.push((cycle, input));
        }
        let inputs = &mut self.core()?.s.inputs;
        for (cycle, input) in parsed {
            inputs.schedule(cycle, input);
        }
        Ok(())
    }

    /// Drop every pending scheduled input.
    fn clear_inputs(&self) -> PyResult<()> {
        self.core()?.s.inputs.clear();
        Ok(())
    }

    /// `(frame, line, line_cycle)` of the beam at machine `cycle` (an int, or arrays for an
    /// array of cycles).
    fn beam<'py>(&self, cycle: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = cycle.py();
        let vic = &self.core()?.s.vic;
        if let Some(c) = exact_int(cycle) {
            return Ok(vic.beam_at(c).into_pyobject(py)?.into_any());
        }
        let args = (cycle, vic.beam_origin(), vic.lines(), vic.cycles_per_line());
        inputs_module(py)?.getattr("beam")?.call1(args)
    }

    /// The machine cycle the beam is at `line_cycle` of `line` in `frame` (arrays broadcast).
    fn cycle_of<'py>(
        &self,
        frame: &Bound<'py, PyAny>,
        line: &Bound<'py, PyAny>,
        line_cycle: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = frame.py();
        let vic = &self.core()?.s.vic;
        let (lines, cpl) = (vic.lines(), vic.cycles_per_line());
        if let (Some(f), Some(l), Some(c)) =
            (exact_int(frame), exact_int(line), exact_int(line_cycle))
        {
            if !(0..lines as i64).contains(&l) || !(0..cpl as i64).contains(&c) {
                return Err(PyValueError::new_err(format!(
                    "beam ({l}, {c}) is off the raster"
                )));
            }
            let t = vic.cycle_of(f, l as i32, c as i32);
            return Ok(t.into_pyobject(py)?.into_any());
        }
        let args = (frame, line, line_cycle, vic.beam_origin(), lines, cpl);
        inputs_module(py)?.getattr("cycle_of")?.call1(args)
    }

    #[getter]
    fn watch(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.core()?.watch {
            Watch::All => Ok(watch_all(py)?.clone_ref(py).into_any()),
            Watch::Set(s) => {
                let pcs = (0..=0xFFFFu32).filter(|&a| s.contains(a as u16));
                Ok(PyFrozenSet::new(py, pcs)?.into_any().unbind())
            }
        }
    }

    #[setter]
    fn set_watch(&self, watch: &Bound<'_, PyAny>) -> PyResult<()> {
        self.core()?.watch = to_watch(watch)?;
        Ok(())
    }

    /// Call `callback(machine)` before decoding at any pc in `watch` (a set or `WATCH_ALL`).
    #[pyo3(signature = (callback, watch))]
    fn set_trap(&self, callback: Py<PyAny>, watch: &Bound<'_, PyAny>) -> PyResult<()> {
        let core = self.core()?;
        core.watch = to_watch(watch)?;
        core.trap_set = true;
        self.hooks().trap = Some(callback);
        Ok(())
    }

    /// Watch nothing until the CPU first reaches `idle_pc`, then everything.
    fn arm_at(&self, idle_pc: u16) -> PyResult<()> {
        let core = self.core()?;
        core.arm_pc = Some(idle_pc);
        core.armed = false;
        core.watch = Watch::none();
        Ok(())
    }

    /// Call `callback(machine)` after a write to `$00`/`$01` once armed.
    fn on_port_write(&self, callback: Option<Py<PyAny>>) -> PyResult<()> {
        self.core()?.port_set = callback.is_some();
        self.hooks().port = callback;
        Ok(())
    }

    /// Call `callback(machine)` before every decode (slow); `None` removes it.
    fn set_decode_hook(&self, callback: Option<Py<PyAny>>) -> PyResult<()> {
        self.core()?.decode_set = callback.is_some();
        self.hooks().decode = callback;
        Ok(())
    }

    /// Watch the CPU's data accesses of `lo..=hi` (`kind` `"r"`, `"w"` or `"rw"`), meeting
    /// `(byte & mask) == (value & mask)` when `value` is given, with `changed` writes that
    /// change the byte only, and without `dummy` no dummy access. A hit stops the run at the
    /// next decode (docs/native.md, Watchpoints). Returns the watchpoint's id.
    #[pyo3(signature = (lo, hi, kind="rw", value=None, mask=0xFF, changed=false, dummy=true))]
    #[allow(clippy::too_many_arguments)]
    fn watchpoint(
        &self,
        lo: i64,
        hi: i64,
        kind: &str,
        value: Option<i64>,
        mask: i64,
        changed: bool,
        dummy: bool,
    ) -> PyResult<u32> {
        let w = watchpoint_of(lo, hi, kind, value, mask, changed, dummy)?;
        let core = self.core()?;
        Ok(core.s.wp.get_or_insert_with(Box::default).add(w))
    }

    /// Stop runs at a decode of `addr`, before its instruction runs (docs/native.md,
    /// Watchpoints). Returns the breakpoint's id.
    fn breakpoint(&self, addr: i64) -> PyResult<u32> {
        let addr = address(addr)?;
        let core = self.core()?;
        Ok(core.s.wp.get_or_insert_with(Box::default).add_break(addr))
    }

    fn _break_range(&self, lo: u16, hi: u16, unit: Option<u8>) -> PyResult<u32> {
        if lo > hi {
            return Err(PyValueError::new_err("empty breakpoint range"));
        }
        let wp = match unit {
            Some(u) => self.stopping(u)?.wp_mut(),
            None => self.core()?.s.wp.get_or_insert_with(Box::default),
        };
        Ok(wp.add_break_range(lo, hi))
    }

    /// Clear breakpoint `id`.
    fn clear_breakpoint(&self, id: u32) -> PyResult<()> {
        let core = self.core()?;
        if !core.s.wp.as_deref_mut().is_some_and(|w| w.remove_break(id)) {
            return Err(PyValueError::new_err(format!("no breakpoint {id}")));
        }
        Ok(())
    }

    /// The breakpoints set, oldest first: `Breakpoint(id, addr)`.
    fn breakpoints<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        breakpoints_out(py, self.core()?.s.wp.as_deref())
    }

    /// The watchpoint hits waiting for a decode to stop at: the C64's, or with `unit` that
    /// drive's, waiting for an instruction start.
    #[pyo3(signature = (unit=None))]
    fn pending_hits(&self, unit: Option<u8>) -> PyResult<usize> {
        let wps = match unit {
            None => self.core()?.s.wp.as_deref(),
            Some(u) => self.attached(u)?.wp(),
        };
        Ok(wps.map_or(0, |w| w.hits.len()))
    }

    /// The id of the breakpoint owed at this decode (with `unit`, that drive's instruction
    /// start), delivered by a run after the hits waiting; `None` when none is owed.
    #[pyo3(signature = (unit=None))]
    fn pending_break(&self, unit: Option<u8>) -> PyResult<Option<u32>> {
        match unit {
            None => Ok(self.core()?.pending_break()),
            Some(u) => Ok(self.attached(u)?.pending_break()),
        }
    }

    /// Discard pending hits and/or the owed breakpoint. On a drive, brk also
    /// cancels a pending step or run to a cycle.
    #[pyo3(signature = (unit=None, *, hits=true, brk=true))]
    fn drop_hits(&self, unit: Option<u8>, hits: bool, brk: bool) -> PyResult<()> {
        match unit {
            None => {
                if let Some(w) = self.core()?.s.wp.as_deref_mut() {
                    w.discard(hits, brk);
                }
            }
            Some(u) => {
                let d = self.attached(u)?;
                d.wp_mut().discard(hits, brk);
                if brk {
                    d.drop_goal();
                }
            }
        }
        Ok(())
    }

    /// Run until drive `unit`'s CPU starts its next instruction, stopping the whole machine
    /// there as a drive breakpoint does (docs/drives.md, Drive steps), or at a stop met
    /// first, the step then waiting for the next run; or until the C64's next instruction
    /// starts on or after `limit`. The stop the run ended at (`last_stop`), `None` at the
    /// limit.
    #[pyo3(signature = (unit, limit=None))]
    fn drive_step<'py>(
        slf: &Bound<'py, Self>,
        unit: u8,
        limit: Option<i64>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let me = slf.get();
        me.stopping(unit)?.step().map_err(PyRuntimeError::new_err)?;
        Self::run_bus(slf, None, limit)?;
        me.last_stop(slf.py())
    }

    /// Run until drive `unit`'s CPU stands at its first instruction start at or after its
    /// cycle `cycle`, stopped there as a drive breakpoint leaves it (docs/drives.md, Drive
    /// steps): `"reached"`; `"stopped"` at a stop met first, `"limit"` when the C64's next
    /// instruction starts on or after `limit` first, the goal waiting for the next run.
    #[pyo3(signature = (unit, cycle, limit=None))]
    fn run_until_drive(
        slf: &Bound<'_, Self>,
        unit: u8,
        cycle: u64,
        limit: Option<i64>,
    ) -> PyResult<&'static str> {
        let me = slf.get();
        me.stopping(unit)?
            .until(cycle)
            .map_err(PyValueError::new_err)?;
        let why = Self::run_bus(slf, None, limit)?;
        Ok(if me.attached(unit)?.goal().is_none() {
            "reached"
        } else if why == Until::Stopped {
            "stopped"
        } else {
            "limit"
        })
    }

    /// The drive cycle drive `unit`'s step or run to a cycle waits for (the first
    /// instruction start at or after it), or `None`.
    fn pending_step(&self, unit: u8) -> PyResult<Option<u64>> {
        Ok(self.attached(unit)?.goal().map(|g| g.cycle))
    }

    /// Start a fresh CPU data access log.
    #[pyo3(signature = (limit=4096))]
    fn access_arm(&self, limit: usize) -> PyResult<()> {
        if limit == 0 {
            return Err(PyValueError::new_err("a log of no accesses"));
        }
        let core = self.core()?;
        let first = core.start();
        let boundary = core.boundary();
        let wp = core.s.wp.get_or_insert_with(Box::default);
        if boundary && !wp.any() {
            wp.fetch(first);
        }
        wp.accesses = wp::AccessLog {
            active: boundary,
            limit,
            ..Default::default()
        };
        Ok(())
    }

    fn access_disarm(&self) -> PyResult<()> {
        if let Some(wp) = self.core()?.s.wp.as_deref_mut() {
            wp.accesses = wp::AccessLog::default();
        }
        Ok(())
    }

    #[getter]
    fn access_armed(&self) -> PyResult<bool> {
        Ok(self
            .core()?
            .s
            .wp
            .as_deref()
            .is_some_and(|wp| wp.accesses.limit != 0))
    }

    /// The accesses the capture ring holds, 0 when disarmed.
    #[getter]
    fn access_limit(&self) -> PyResult<usize> {
        let wp = self.core()?.s.wp.as_deref();
        Ok(wp.map_or(0, |wp| wp.accesses.limit))
    }

    /// CPU data accesses and count lost since the previous drain.
    #[pyo3(signature = (take=true))]
    fn access_array<'py>(
        &self,
        py: Python<'py>,
        take: bool,
    ) -> PyResult<(Bound<'py, PyAny>, usize)> {
        const SIZE: usize = 28;
        let numpy = py.import("numpy")?;
        let dtype = machine_tuple(py, "ACCESS_DTYPE")?;
        let wp = self.core()?.s.wp.get_or_insert_with(Box::default);
        let log = &mut wp.accesses;
        let data = PyBytes::new_with(py, log.rows.len() * SIZE, |buf| {
            for (r, chunk) in log.rows.iter().zip(buf.as_chunks_mut::<SIZE>().0) {
                chunk[..8].copy_from_slice(&r.cycle.to_ne_bytes());
                chunk[8..16].copy_from_slice(&r.start.to_ne_bytes());
                chunk[16..18].copy_from_slice(&r.pc.to_ne_bytes());
                chunk[18..20].copy_from_slice(&r.op.to_ne_bytes());
                chunk[20..22].copy_from_slice(&r.addr.to_ne_bytes());
                chunk[22..24].copy_from_slice(&r.mapping.to_ne_bytes());
                chunk[24..].copy_from_slice(&[r.value, r.chip, r.write as u8, r.dummy as u8]);
            }
            Ok(())
        })?;
        let out = numpy.call_method1("frombuffer", (data, dtype))?;
        let dropped = log.dropped;
        if take {
            log.rows.clear();
            log.dropped = 0;
        }
        Ok((out, dropped))
    }

    /// Record the latest C64 instruction starts, discarding any earlier history.
    #[pyo3(signature = (limit=4096))]
    fn history_arm(&self, limit: usize) -> PyResult<()> {
        if limit == 0 {
            return Err(PyValueError::new_err("a history of no instructions"));
        }
        self.core()?.history = moses_core::machine::History::new(limit);
        Ok(())
    }

    /// Stop recording C64 instructions and clear the ring.
    fn history_disarm(&self) -> PyResult<()> {
        self.core()?.history = moses_core::machine::History::default();
        Ok(())
    }

    #[getter]
    fn history_armed(&self) -> PyResult<bool> {
        Ok(self.core()?.history.enabled())
    }

    /// The instructions the history ring holds, 0 when disarmed.
    #[getter]
    fn history_limit(&self) -> PyResult<usize> {
        Ok(self.core()?.history.depth())
    }

    /// C64 instruction starts, oldest first. With take=True, drain the ring.
    #[pyo3(signature = (take=false))]
    fn history<'py>(&self, py: Python<'py>, take: bool) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let cls = machine_tuple(py, "C64Instruction")?;
        let h = &mut self.core()?.history;
        let out = h
            .rows
            .iter()
            .map(|r| {
                let [a, x, y, sp, p] = r.regs;
                let bytes = PyBytes::new(py, &r.bytes);
                let interrupt = match r.via {
                    moses_core::profile::K_IRQ => Some("IRQ"),
                    moses_core::profile::K_NMI => Some("NMI"),
                    moses_core::profile::K_BRK => Some("BRK"),
                    _ => None,
                };
                cls.call1((r.clock, r.pc, a, x, y, sp, p, bytes, interrupt))
            })
            .collect::<PyResult<Vec<_>>>()?;
        if take {
            h.rows.clear();
        }
        Ok(out)
    }

    /// Packed C64 instruction starts in fetch order. Both history views share a ring.
    #[pyo3(signature = (take=true))]
    fn history_array<'py>(&self, py: Python<'py>, take: bool) -> PyResult<Bound<'py, PyAny>> {
        const SIZE: usize = 15;
        let numpy = py.import("numpy")?;
        let dtype = machine_tuple(py, "HISTORY_DTYPE")?;
        let h = &mut self.core()?.history;
        let data = PyBytes::new_with(py, h.rows.len() * SIZE, |buf| {
            for (row, chunk) in h.rows.iter().zip(buf.as_chunks_mut::<SIZE>().0) {
                chunk[..8].copy_from_slice(&row.clock.to_ne_bytes());
                chunk[8..10].copy_from_slice(&row.pc.to_ne_bytes());
                chunk[10..12].copy_from_slice(&row.mapping.to_ne_bytes());
                chunk[12..].copy_from_slice(&row.bytes);
            }
            Ok(())
        })?;
        let out = numpy.call_method1("frombuffer", (data, dtype))?;
        if take {
            h.rows.clear();
        }
        Ok(out)
    }

    /// Record the first fetch of each opcode at each PC from now, dropping any recorded.
    fn coverage_arm(&self) -> PyResult<()> {
        self.core()?.coverage = Some(Box::default());
        Ok(())
    }

    /// Stop recording opcode coverage and drop it.
    fn coverage_disarm(&self) -> PyResult<()> {
        self.core()?.coverage = None;
        Ok(())
    }

    #[getter]
    fn coverage_armed(&self) -> PyResult<bool> {
        Ok(self.core()?.coverage.is_some())
    }

    /// The first fetch of each opcode at each PC, in execution order. With take=True, each
    /// is recorded again when it next runs.
    #[pyo3(signature = (take=true))]
    fn coverage_array<'py>(&self, py: Python<'py>, take: bool) -> PyResult<Bound<'py, PyAny>> {
        const SIZE: usize = 11;
        let numpy = py.import("numpy")?;
        let dtype = machine_tuple(py, "COVERAGE_DTYPE")?;
        let mut coverage = self.core()?.coverage.as_deref_mut();
        let rows = coverage.as_deref().map_or(&[][..], |c| c.rows());
        let data = PyBytes::new_with(py, rows.len() * SIZE, |buf| {
            for (row, chunk) in rows.iter().zip(buf.as_chunks_mut::<SIZE>().0) {
                chunk[..8].copy_from_slice(&row.cycle.to_ne_bytes());
                chunk[8..10].copy_from_slice(&row.pc.to_ne_bytes());
                chunk[10] = row.op;
            }
            Ok(())
        })?;
        let out = numpy.call_method1("frombuffer", (data, dtype))?;
        if let (true, Some(c)) = (take, coverage.as_mut()) {
            c.clear();
        }
        Ok(out)
    }

    /// C64 or attached drive instruction starts in host and local cycles.
    #[pyo3(signature = (unit=None, take=true))]
    fn execution_array<'py>(
        &self,
        py: Python<'py>,
        unit: Option<u8>,
        take: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        const SIZE: usize = 29;
        let numpy = py.import("numpy")?;
        let dtype = machine_tuple(py, "EXECUTION_DTYPE")?;
        let h = match unit {
            Some(unit) => &mut self.attached(unit)?.history,
            None => &mut self.core()?.history,
        };
        let data = PyBytes::new_with(py, h.rows.len() * SIZE, |buf| {
            for (row, chunk) in h.rows.iter().zip(buf.as_chunks_mut::<SIZE>().0) {
                chunk[..8].copy_from_slice(&row.host_cycle.to_ne_bytes());
                chunk[8..16].copy_from_slice(&row.clock.to_ne_bytes());
                chunk[16..18].copy_from_slice(&row.pc.to_ne_bytes());
                chunk[18..20].copy_from_slice(&row.mapping.to_ne_bytes());
                chunk[20..23].copy_from_slice(&row.bytes);
                chunk[23..28].copy_from_slice(&row.regs);
                chunk[28] = row.via;
            }
            Ok(())
        })?;
        let out = numpy.call_method1("frombuffer", (data, dtype))?;
        if take {
            h.rows.clear();
        }
        Ok(out)
    }

    /// Record drive `unit`'s latest `limit` instruction starts from now, in the history the
    /// binary monitor serves (docs/drives.md, Drive steps); a re-arm starts afresh.
    #[pyo3(signature = (unit, limit=4096))]
    fn drive_history_arm(&self, unit: u8, limit: usize) -> PyResult<()> {
        if limit == 0 {
            return Err(PyValueError::new_err("a history of no instructions"));
        }
        self.stopping(unit)?.history = moses_core::machine::History::new(limit);
        Ok(())
    }

    /// Stop recording drive `unit`'s instruction starts, dropping them.
    fn drive_history_disarm(&self, unit: u8) -> PyResult<()> {
        self.stopping(unit)?.history = moses_core::machine::History::default();
        Ok(())
    }

    /// Whether drive `unit`'s instruction starts are recorded.
    fn drive_history_armed(&self, unit: u8) -> PyResult<bool> {
        Ok(self.attached(unit)?.history.enabled())
    }

    /// Drive `unit`'s latest instruction starts recorded, oldest first, as
    /// `vagrant_moses.machine.Instruction(cycle, pc, a, x, y, sp, p, bytes)`; `take` empties
    /// the record. Empty while not recording.
    #[pyo3(signature = (unit, take=false))]
    fn drive_history<'py>(
        &self,
        py: Python<'py>,
        unit: u8,
        take: bool,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let cls = machine_tuple(py, "Instruction")?;
        let h = &mut self.attached(unit)?.history;
        let out = h
            .rows
            .iter()
            .map(|r| {
                let [a, x, y, sp, p] = r.regs;
                let bytes = PyBytes::new(py, &r.bytes);
                cls.call1((r.clock, r.pc, a, x, y, sp, p, bytes))
            })
            .collect::<PyResult<Vec<_>>>()?;
        if take {
            h.rows.clear();
        }
        Ok(out)
    }

    /// Clear watchpoint `id`, and a hit of it the run has yet to stop at.
    fn clear_watchpoint(&self, id: u32) -> PyResult<()> {
        let core = self.core()?;
        if !core.s.wp.as_deref_mut().is_some_and(|w| w.remove(id)) {
            return Err(PyValueError::new_err(format!("no watchpoint {id}")));
        }
        Ok(())
    }

    /// The watchpoints set, oldest first: `Watchpoint(id, lo, hi, kind, value, mask, changed,
    /// dummy)`.
    fn watchpoints<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        watchpoints_out(py, self.core()?.s.wp.as_deref())
    }

    /// The watchpoint hit or breakpoint the last run stopped at, `Stop(reason, pc, addr,
    /// value, old, target, cycle, dummy, targets, write, chip, unit)` with `reason`
    /// `"watch"` or `"break"` and `unit` the drive's that stopped (None: the C64's); `None`
    /// when it ended otherwise.
    #[getter]
    fn last_stop<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let core = self.core()?;
        if let Some(stop) = core.last_stop.clone() {
            let bank = match stop {
                Stop::Break { pc, .. } => wp::bank(&core.s, wp::chip(&core.s, pc, false)),
                Stop::Watch(_) | Stop::Step { .. } => None,
            };
            return stop_out(py, stop, None, bank).map(Some);
        }
        if self.owner.here() {
            return Ok(None);
        }
        // SAFETY: idle machine (not from a hook), GIL held.
        let (bus, units) = unsafe { (&mut *self.bus.get(), &*self.units.get()) };
        let Some(bus) = bus.as_mut() else {
            return Ok(None);
        };
        for (p, &unit) in bus.peers.iter_mut().zip(units) {
            let d: &mut moses_core::drive::Drive = p.as_any().downcast_mut().expect("a drive");
            if let Some(stop) = d.last_stop.clone() {
                return stop_out(py, stop, Some(unit), None).map(Some);
            }
        }
        Ok(None)
    }

    /// Watch drive `unit`'s CPU's data accesses as `watchpoint` does the C64's
    /// (docs/drives.md, Stops): a hit stops the run at the drive's next instruction start.
    /// Returns the watchpoint's id, counted per unit.
    #[pyo3(signature = (unit, lo, hi, kind="rw", value=None, mask=0xFF, changed=false, dummy=true))]
    #[allow(clippy::too_many_arguments)]
    fn drive_watchpoint(
        &self,
        unit: u8,
        lo: i64,
        hi: i64,
        kind: &str,
        value: Option<i64>,
        mask: i64,
        changed: bool,
        dummy: bool,
    ) -> PyResult<u32> {
        let w = watchpoint_of(lo, hi, kind, value, mask, changed, dummy)?;
        Ok(self.stopping(unit)?.wp_mut().add(w))
    }

    /// Stop runs where drive `unit`'s CPU starts the instruction at `addr`, before it runs
    /// (docs/drives.md, Stops). Returns the breakpoint's id, counted per unit.
    fn drive_breakpoint(&self, unit: u8, addr: i64) -> PyResult<u32> {
        let addr = address(addr)?;
        Ok(self.stopping(unit)?.wp_mut().add_break(addr))
    }

    /// Clear drive `unit`'s watchpoint `id`, and a hit of it the run has yet to stop at.
    fn drive_clear_watchpoint(&self, unit: u8, id: u32) -> PyResult<()> {
        if !self.stopping(unit)?.wp_mut().remove(id) {
            return Err(PyValueError::new_err(format!(
                "no watchpoint {id} on drive {unit}"
            )));
        }
        Ok(())
    }

    /// Clear drive `unit`'s breakpoint `id`.
    fn drive_clear_breakpoint(&self, unit: u8, id: u32) -> PyResult<()> {
        if !self.stopping(unit)?.wp_mut().remove_break(id) {
            return Err(PyValueError::new_err(format!(
                "no breakpoint {id} on drive {unit}"
            )));
        }
        Ok(())
    }

    /// Drive `unit`'s watchpoints, oldest first, as `watchpoints`.
    fn drive_watchpoints<'py>(
        &self,
        py: Python<'py>,
        unit: u8,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        watchpoints_out(py, self.attached(unit)?.wp())
    }

    /// Drive `unit`'s breakpoints, oldest first, as `breakpoints`.
    fn drive_breakpoints<'py>(
        &self,
        py: Python<'py>,
        unit: u8,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        breakpoints_out(py, self.attached(unit)?.wp())
    }

    fn __getitem__(&self, addr: i64) -> PyResult<u8> {
        let core = self.core()?;
        let mut host = self.host();
        let v = core.peek(&mut host, (addr & 0xFFFF) as u16);
        host.err.map_or(Ok(v), Err)
    }

    fn _monitor_record(&self, unit: u8, depth: usize) -> PyResult<usize> {
        let history = if unit == 0 {
            &mut self.core()?.history
        } else {
            &mut self.attached(unit)?.history
        };
        Ok(std::mem::replace(history, moses_core::machine::History::new(depth)).depth())
    }

    fn _monitor_history<'py>(
        &self,
        py: Python<'py>,
        unit: u8,
        count: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let history = if unit == 0 {
            &self.core()?.history
        } else {
            &self.attached(unit)?.history
        };
        let n = history.rows.len().min(count);
        let mut out = Vec::with_capacity(4 + n * 48);
        out.extend((n as u32).to_le_bytes());
        for row in history.rows.iter().skip(history.rows.len() - n) {
            out.extend([47, 8, 0]);
            let [a, x, y, sp, p] = row.regs;
            for (id, v) in [a.into(), x.into(), y.into(), row.pc, sp.into(), p.into()]
                .into_iter()
                .enumerate()
            {
                out.extend([3, id as u8]);
                out.extend(v.to_le_bytes());
            }
            out.extend([3, 8, 255, 255, 3, 9, 255, 255]);
            out.extend(row.clock.to_le_bytes());
            out.push(4);
            out.extend(row.bytes);
            out.push(255);
        }
        Ok(PyBytes::new(py, &out))
    }

    fn _monitor_reset_drive(&self, unit: u8) -> PyResult<()> {
        self.attached(unit)?.reset();
        Ok(())
    }

    /// `count` bytes from `start`, ending at `$FFFF` at the latest, as a monitor reads them.
    /// `space` 0 is the C64 and `space` 1.. the drive on unit `space + 7`. A C64 read takes
    /// `bank` 0 as the CPU's mapping, 1 as RAM, 2 as RAM with the BASIC, character and
    /// KERNAL ROMs in place and 3 as bank 2 with I/O at `$D000-$DFFF`; a drive ignores
    /// `bank`. With
    /// `effects` a register read is the CPU's own, changing what a read changes; without,
    /// it is the value such a read would give and the machine's state is kept.
    fn monitor_read<'py>(
        &self,
        py: Python<'py>,
        space: u8,
        start: u16,
        count: u32,
        bank: u16,
        effects: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let range = start as u32..(start as u32 + count.min(65536)).min(65536);
        let mut out = Vec::with_capacity(range.len());
        if space != 0 {
            let drive = self.attached(space.saturating_add(7))?;
            for addr in range {
                out.push(if effects {
                    drive.cpu_read(addr as u16)
                } else {
                    drive.peek(addr as u16)
                });
            }
        } else {
            let core = self.core()?;
            let mut host = self.host();
            for addr in range {
                let addr = addr as u16;
                let page = core.s.monitor_page(bank, addr);
                out.push(if bank == 0 && addr < 2 {
                    core.peek(&mut host, addr)
                } else if page != moses_core::sys::IO {
                    core.s.image(page)[addr as usize]
                } else if effects {
                    core.s.io_get(&mut host, addr)
                } else {
                    core.s.io_peek(addr)
                });
            }
            if effects {
                core.s.flush(&mut host);
            }
            if let Some(err) = host.err {
                return Err(err);
            }
        }
        Ok(PyBytes::new(py, &out))
    }

    /// Write `data` into the C64's memory from `start`, wrapping at `$FFFF`, as a monitor
    /// edit. `bank` is `monitor_read`'s: 0 writes as the CPU does under its mapping, and an
    /// I/O address of bank 0 or 3 writes the register; any other address writes RAM in
    /// bank 1, and in banks 2 and 3 only where no ROM is. A write at a decode makes the run
    /// decode the instruction there again, and a write to `$00`/`$01` calls the port hook.
    /// `drive_write` writes a drive's memory.
    fn monitor_write(slf: &Bound<'_, Self>, start: u16, bank: u16, data: &[u8]) -> PyResult<()> {
        let me = slf.get();
        let core = me.core()?;
        let mut host = me.host();
        core.monitor_edit();
        for (offset, value) in data.iter().copied().enumerate() {
            let addr = start.wrapping_add(offset as u16);
            let page = core.s.monitor_page(bank, addr);
            if page == moses_core::sys::IO {
                core.s.io_put(&mut host, addr, value);
            } else if bank == 0 {
                core.poke(addr, value);
            } else if page == 0 {
                core.s.ram[addr as usize] = value;
            }
        }
        core.s.flush(&mut host);
        if let Some(err) = host.err {
            return Err(err);
        }
        Self::port_hook(slf, core)
    }

    /// Start a new interval for NativeSid source addresses.
    fn clear_last_load(&self) -> PyResult<()> {
        self.core()?.s.last_load = -1;
        Ok(())
    }

    /// A read of the I/O page `$D000-$DFFF`, whatever the banking.
    fn io_read(&self, addr: i64) -> PyResult<u8> {
        let core = self.core()?;
        let mut host = self.host();
        let v = core.s.io_get(&mut host, (addr & 0xFFFF) as u16);
        core.s.flush(&mut host);
        host.err.map_or(Ok(v), Err)
    }

    /// A write to the I/O page `$D000-$DFFF` now, bypassing the pending-write queue.
    fn io_write(&self, addr: i64, value: i64) -> PyResult<()> {
        let core = self.core()?;
        let mut host = self.host();
        core.s
            .io_put(&mut host, (addr & 0xFFFF) as u16, byte(value)?);
        core.s.flush(&mut host);
        host.err.map_or(Ok(()), Err)
    }

    fn __setitem__(slf: &Bound<'_, Self>, addr: i64, value: i64) -> PyResult<()> {
        let me = slf.get();
        let core = me.core()?;
        core.poke((addr & 0xFFFF) as u16, byte(value)?);
        Self::port_hook(slf, core)
    }

    /// Run the CPU and the chips up to cycle `limit`, with the GIL released; `boundary` runs
    /// on to the first decode at or after it, the CPU at an instruction boundary.
    /// An optional absolute path to a trusted native translation supplies instruction
    /// semantics through the moses_step_v1 ABI. It runs with the process's privileges.
    #[pyo3(signature = (limit, boundary = false, *, translation=None))]
    fn run(
        slf: &Bound<'_, Self>,
        limit: i64,
        boundary: bool,
        translation: Option<std::path::PathBuf>,
    ) -> PyResult<()> {
        let library = translation.map(lift::open).transpose()?;
        let me = slf.get();
        let py = slf.py();
        let _claims = me.claim()?;
        let mut host = me.host();
        host.lift = library.as_ref().map(|(_, step)| *step);
        host.me = Some(slf.clone().unbind());
        host.hooks = me.hooks().clone_ref(py);
        // SAFETY: claimed above; the claim is dropped only after the run returns.
        let core = CorePtr(unsafe { &mut **me.core.get() });
        // SAFETY: as for the core: the bus is reached only under the claim.
        let bus = BusPtr(unsafe { &mut *me.bus.get() });
        let err = py.detach(|| {
            let (core, bus) = (core, bus);
            // SAFETY: as above; the pointees outlive this closure.
            let (core, bus) = unsafe { (&mut *core.0, &mut *bus.0) };
            match bus {
                // The first fetch leaves the bus at the reset instruction's start.
                Some(_) if core.reset_pending() && limit == core.t + 1 => {
                    core.run_boundary(&mut host, limit)
                }
                Some(_) if boundary && limit == core.t && !core.boundary() => {
                    core.run_boundary(&mut host, limit)
                }
                Some(bus) => bus.run(core, &mut host, limit),
                None if boundary => core.run_boundary(&mut host, limit),
                None => core.run(&mut host, limit),
            }
            host.err.take()
        });
        err.map_or(Ok(()), Err)
    }

    /// An independent machine that runs cycle-identically to this one from here on.
    ///
    /// Everything the machine models is copied. Python SID devices are shared; each
    /// `NativeSid` is copied with empty write logs. Events collect into the copy's
    /// `events` (no `on_event` sink); `on_io`, the trap, decode and port hooks are not
    /// carried over. Refused while the machine runs or the SMC recorder is armed.
    fn clone(slf: &Bound<'_, Self>) -> PyResult<Py<Machine>> {
        let me = slf.get();
        let _claims = me.claim()?;
        // SAFETY: claimed above, so no run or hook holds the core.
        let mut core = unsafe { &*me.core.get() }
            .fork()
            .ok_or_else(|| PyRuntimeError::new_err("the SMC recorder is armed"))?;
        core.bare();
        // SAFETY: claimed above, so no run holds the bus.
        let bus = match unsafe { &mut *me.bus.get() } {
            Some(b) => Some(b.fork().map_err(PyRuntimeError::new_err)?),
            None => None,
        };
        let m = Self::adopt(slf, core)?;
        let c = m.get();
        // SAFETY: the clone is new; nothing else reaches it yet.
        unsafe {
            *c.bus.get() = bus;
            *c.units.get() = (*me.units.get()).clone();
        }
        c.bus_rise
            .store(me.bus_rise.load(Ordering::Relaxed), Ordering::Relaxed);
        Ok(m)
    }

    /// The I/O chips as a `jennings.device.v1` capsule for jennings' proofs (docs/devices.md).
    ///
    /// jennings' cycle `t` is machine cycle `t + offset`. `entry` lists the host's accesses
    /// before each call's entry as `(dt, addr, act)`: `act` `None` reads, a byte writes,
    /// `"inc"`/`"dec"`/`"asl"`/`"lsr"` read-modify-write. `leave` is `(kinds, ops)`: the host's
    /// cycles after each return (`"R"`/`"W"` each) and its accesses, `dt` a cycle's index.
    /// `driver` `(ret, play, (a, x, y, sp, p))` instead runs this machine's driver between
    /// calls on the device's own CPU, from `ret` with play's entry registers to the fetch at
    /// `play`, the device's `next_entry` then scheduling the calls; `quiet` lists the driver's
    /// instructions whose device reads reach neither memory nor play's registers.
    /// `max_cycles` is the least `max_cycles` of the proofs the device is to be exact under:
    /// given, a part's timing stays out of its canonical state until the calls can see it;
    /// `None` keeps it in from the start.
    #[pyo3(signature = (offset=0, entry=None, leave=None, driver=None, quiet=None, max_cycles=None))]
    #[allow(clippy::type_complexity)]
    fn device<'py>(
        slf: &Bound<'py, Self>,
        offset: i64,
        entry: Option<Vec<(i64, u16, Bound<'py, PyAny>)>>,
        leave: Option<(String, Vec<(i64, u16, Bound<'py, PyAny>)>)>,
        driver: Option<(u16, u16, (u8, u8, u8, u8, u8))>,
        quiet: Option<Vec<u16>>,
        max_cycles: Option<u64>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let me = slf.get();
        let _claims = me.claim()?;
        let entry = host_ops(entry)?;
        let leave = match leave {
            None => device::HostCode::default(),
            Some((kinds, ops)) => {
                let reads = kinds
                    .chars()
                    .map(|c| match c {
                        'R' => Ok(true),
                        'W' => Ok(false),
                        _ => Err(PyValueError::new_err("leave kinds are R or W")),
                    })
                    .collect::<PyResult<Vec<bool>>>()?;
                let ops = host_ops(Some(ops))?;
                if ops.iter().any(|o| o.dt < 0 || o.dt as usize >= reads.len()) {
                    return Err(PyValueError::new_err("a leave access outside its cycles"));
                }
                device::HostCode { reads, ops }
            }
        };
        // SAFETY: claimed above, so no run or hook holds the core.
        let core = unsafe { &*me.core.get() };
        let mut c64 =
            device::C64::new(core, offset, entry, leave).map_err(PyValueError::new_err)?;
        if let Some(limit) = max_cycles {
            c64 = c64.with_limit(limit);
        }
        if let Some((ret, play, regs)) = driver {
            c64 = c64
                .with_driver(core, ret, play, regs, &quiet.unwrap_or_default())
                .map_err(PyValueError::new_err)?;
        }
        let exported = Box::into_raw(device::device(c64));
        // SAFETY: `exported` is live until the capsule's destructor drops it; the capsule's
        // pointer is its device, which lives as long.
        unsafe {
            let ptr = std::ptr::NonNull::new_unchecked((*exported).device() as *mut c_void);
            let cap = PyCapsule::new_with_pointer_and_destructor(
                slf.py(),
                ptr,
                c"jennings.device.v1",
                Some(drop_device),
            )
            .inspect_err(|_| drop(Box::from_raw(exported)))?;
            cap.set_context(exported as *mut c_void)?;
            Ok(cap)
        }
    }

    /// Run driver program `program` (a `vagrant_moses.program.Program` or its `Code`) here,
    /// with the GIL released; returns its `Outcome`.
    fn run_program(slf: &Bound<'_, Self>, program: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let me = slf.get();
        let py = slf.py();
        let code = Code::of(program)?;
        let _claims = me.claim()?;
        // SAFETY: claimed above; the claim is dropped only after the run returns.
        let core = CorePtr(unsafe { &mut **me.core.get() });
        if unsafe { &*core.0 }.s.rec.is_some() {
            return Err(PyRuntimeError::new_err("the SMC recorder is armed"));
        }
        let mut host = me.host();
        let (out, err) = py.detach(|| {
            let core = core;
            // SAFETY: as above; the pointee outlives this closure.
            let out = prog::run(unsafe { &mut *core.0 }, &mut host, &code);
            (out, host.err.take())
        });
        err.map_or_else(|| outcome(py, out), Err)
    }

    /// Run each program on its own fork of this idle machine, on `threads` threads (default:
    /// one per core) with the GIL released, in program order; with `keep`, `(outcomes,
    /// forks)`. The SIDs must be `NativeSid`s (their `on_read` is shared by the forks).
    #[pyo3(signature = (programs, threads=None, keep=false))]
    fn run_forks(
        slf: &Bound<'_, Self>,
        programs: &Bound<'_, PyAny>,
        threads: Option<usize>,
        keep: bool,
    ) -> PyResult<Py<PyAny>> {
        let me = slf.get();
        let py = slf.py();
        let codes = programs
            .try_iter()?
            .map(|p| Code::of(&p?))
            .collect::<PyResult<Vec<_>>>()?;
        if me.devs.iter().any(|d| !d.on_read) {
            return Err(PyValueError::new_err(
                "forks share a Python SID device: use a NativeSid",
            ));
        }
        let _claims = me.claim()?;
        // SAFETY: claimed above, so nothing else holds the core until the batch is over.
        let base = CorePtr(unsafe { &mut **me.core.get() });
        if unsafe { &*base.0 }.s.rec.is_some() {
            return Err(PyRuntimeError::new_err("the SMC recorder is armed"));
        }
        let threads = threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            .clamp(1, codes.len().max(1));
        let idle = AtomicPtr::new(ptr::null_mut());
        let devs = &me.devs[..];
        let done = py.detach(|| {
            let base = base;
            // SAFETY: as above; forks only read the base, whose profiler takes in the batch.
            let base = unsafe { &mut *base.0 };
            prog::run_forks(base, &codes, threads, keep, |_| PyHost::new(devs, &idle))
        });
        let (mut outs, mut forks) = (Vec::new(), Vec::new());
        for (o, h, core) in done {
            if let Some(e) = h.err {
                return Err(e);
            }
            outs.push(outcome(py, o)?);
            if let Some(core) = core {
                forks.push(Self::adopt(slf, core)?);
            }
        }
        let outs = PyList::new(py, outs)?.into_any();
        if !keep {
            return Ok(outs.unbind());
        }
        Ok((outs, PyList::new(py, forks)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    /// Arm the segment profiler afresh (`docs/native.md`, Segment profile): segments of at
    /// most `max_insns` instructions, also ended before a pc in `boundaries` or, with `calls`,
    /// after a `JSR`, `RTS` or `RTI`; `enabled=False` disarms it. Forks and clones inherit it.
    #[pyo3(signature = (boundaries=None, max_insns=256, calls=false, enabled=true))]
    fn profile_segments(
        &self,
        boundaries: Option<&Bound<'_, PyAny>>,
        max_insns: u32,
        calls: bool,
        enabled: bool,
    ) -> PyResult<()> {
        if !(1..=MAX_CAP).contains(&max_insns) {
            return Err(PyValueError::new_err(format!(
                "max_insns must be 1 to {MAX_CAP}"
            )));
        }
        let pcs = boundaries.map(pcset).transpose()?.map(Arc::new);
        self.core()?.s.seg = enabled.then(|| Box::new(Segs::new(max_insns, pcs, calls)));
        Ok(())
    }

    /// The segment profile so far (`None` when not armed), with the `top` entry pcs by the
    /// cycles a shared cache would save.
    #[pyo3(signature = (top=10))]
    fn segment_profile<'py>(
        &self,
        py: Python<'py>,
        top: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(g) = self.core()?.s.seg.as_deref_mut() else {
            return Ok(None);
        };
        let s = g.summary(top);
        let t = &s.tot;
        let d = PyDict::new(py);
        let ends = PyDict::new(py);
        for (i, name) in ENDS.iter().enumerate() {
            ends.set_item(name, (t.segs[i], t.cycles[i]))?;
        }
        let saved = PyDict::new(py);
        saved.set_item("machine", t.saved[0])?;
        saved.set_item("batch", t.saved[1])?;
        saved.set_item("global", s.global)?;
        let lengths: Vec<_> = t
            .hist
            .iter()
            .enumerate()
            .filter(|(_, h)| h[0] > 0)
            .map(|(b, h)| (1u64 << b, (2u64 << b) - 1, h[0], h[1]))
            .collect();
        let tops = s
            .top
            .iter()
            .map(|e| {
                let row = PyDict::new(py);
                row.set_item("pc", e.pc)?;
                if e.mapping != 0 {
                    row.set_item("mapping", e.mapping)?;
                    row.set_item("bank", e.mapping >> 7)?;
                }
                row.set_item("keys", e.keys)?;
                row.set_item("occurrences", e.n)?;
                row.set_item("cycles", e.cycles)?;
                row.set_item("saved", e.saved)?;
                row.set_item("first", (e.first >> 32, e.first as u32))?;
                Ok(row)
            })
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("cycles", t.run)?;
        d.set_item("segments", t.segs.iter().sum::<u64>())?;
        d.set_item("segment_cycles", t.cycles.iter().sum::<u64>())?;
        d.set_item(
            "early_cycles",
            EARLY.iter().map(|&i| t.cycles[i]).sum::<u64>(),
        )?;
        d.set_item("instructions", t.insns)?;
        d.set_item("distinct", s.distinct)?;
        d.set_item("recurrent_cycles", s.recurrent)?;
        d.set_item("saved", saved)?;
        d.set_item("ends", ends)?;
        d.set_item("lengths", lengths)?;
        d.set_item("top", tops)?;
        d.set_item("conflicts", t.conflicts)?;
        d.set_item("batches", s.batches)?;
        d.set_item("forks", t.forks)?;
        Ok(Some(d))
    }

    /// Whether the first opcode fetch after reset is still due.
    #[getter]
    fn reset_pending(&self) -> PyResult<bool> {
        Ok(self.core()?.reset_pending())
    }

    /// Set PC to `entry` (default: reset vector) at `cycle` (default: power-on delay).
    #[pyo3(signature = (entry=None, cycle=None))]
    fn reset(slf: &Bound<'_, Self>, entry: Option<u16>, cycle: Option<i64>) -> PyResult<i64> {
        let py = slf.py();
        let me = slf.get();
        let cycle = match cycle {
            Some(c) => c,
            None => py
                .import("vagrant_moses.machine")?
                .getattr("boot_cycle")?
                .call1((me.ntsc,))?
                .extract()?,
        };
        let core = me.core()?;
        let mut host = me.host();
        core.reset(&mut host, entry, cycle);
        if let Some(e) = host.err {
            return Err(e);
        }
        Self::port_hook(slf, core)?;
        Ok(cycle)
    }

    /// A native machine resumed from VICE snapshot `data` (`vagrant_moses.vsf.machine`).
    #[staticmethod]
    #[pyo3(signature = (data, ram, regs, roms=None, sids=None))]
    fn from_vsf<'py>(
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        ram: &Bound<'py, PyAny>,
        regs: &Bound<'py, PyAny>,
        roms: Option<&Bound<'py, PyAny>>,
        sids: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("roms", roms)?;
        kwargs.set_item("sids", sids)?;
        kwargs.set_item("backend", "native")?;
        py.import("vagrant_moses.vsf")?
            .getattr("machine")?
            .call((data, ram, regs), Some(&kwargs))
    }

    /// Put a cartridge on the expansion port: CRT bytes or a `vagrant_moses.cartridge.Cartridge`
    /// (see `vagrant_moses.cartridge.attach`).
    fn attach_cartridge(slf: &Bound<'_, Self>, crt: &Bound<'_, PyAny>) -> PyResult<()> {
        slf.py()
            .import("vagrant_moses.cartridge")?
            .getattr("attach")?
            .call1((slf, crt))?;
        Ok(())
    }

    /// Put a cartridge of CRT hardware type `hw` on the expansion port, EXROM and GAME as its
    /// header asks (`true` asserted, low), its ROM chips `(bank, load address, bytes)`.
    fn _attach_cartridge(
        &self,
        hw: u16,
        exrom: bool,
        game: bool,
        chips: Vec<(u16, u16, Vec<u8>)>,
    ) -> PyResult<()> {
        let cart =
            moses_core::cart::Cart::new(hw, exrom, game, &chips).map_err(PyValueError::new_err)?;
        self.core()?.attach_cart(Some(cart));
        Ok(())
    }

    /// Take the cartridge off the expansion port.
    fn detach_cartridge(&self) -> PyResult<()> {
        self.core()?.attach_cart(None);
        Ok(())
    }

    /// Press the cartridge's freeze button now: it holds NMI and maps itself in Ultimax at
    /// the next interrupt sequence's pushes. `ValueError` without a cartridge that has one.
    fn cartridge_freeze(&self) -> PyResult<()> {
        let core = self.core()?;
        if !core.cart_freeze() {
            return Err(PyValueError::new_err("no cartridge with a freeze button"));
        }
        let mut host = self.host();
        core.s.flush(&mut host);
        host.err.map_or(Ok(()), Err)
    }

    /// The cartridge's state (`docs/devices.md`, Cartridges), or `None` without one.
    fn cart_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let core = self.core()?;
        let Some(c) = core.s.cart.as_deref() else {
            return Ok(None);
        };
        let mode = match c.lines() {
            (false, false) => "off",
            (true, false) => "8k",
            (true, true) => "16k",
            (false, true) => "ultimax",
        };
        let d = PyDict::new(py);
        d.set_item("hw_type", c.hw)?;
        d.set_item("bank", c.bank)?;
        d.set_item("banks", c.banks())?;
        d.set_item("mode", mode)?;
        d.set_item("exrom", !c.exrom as u8)?;
        d.set_item("game", !c.game as u8)?;
        d.set_item("enabled", c.enabled)?;
        d.set_item("ram", c.ram_on)?;
        d.set_item("ram_size", c.ram.len())?;
        d.set_item("freezing", c.freezing)?;
        d.set_item("nmi", core.s.ln.nmi_cart)?;
        d.set_item("reg", c.reg)?;
        d.set_item("ctrl", c.ctrl)?;
        Ok(Some(d))
    }

    /// Bank `bank` of the cartridge's `"roml"` or `"romh"` ROM, or its `"ram"` (bank 0).
    fn cart_bank<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        bank: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let core = self.core()?;
        let c = core
            .s
            .cart
            .as_deref()
            .ok_or_else(|| PyValueError::new_err("no cartridge"))?;
        let data = match kind {
            "roml" | "romh" => c.bank_rom(kind == "romh", bank),
            "ram" if bank == 0 => Some(&c.ram[..]),
            _ => None,
        };
        let data = data.ok_or_else(|| PyValueError::new_err(format!("no {kind} bank {bank}")))?;
        Ok(PyBytes::new(py, data))
    }

    /// Attach a 1541 or 1571 as `unit` (see `vagrant_moses.drive.attach`).
    #[pyo3(signature = (unit=8, model="1541", disk=None, rom=None))]
    fn attach_drive<'py>(
        slf: &Bound<'py, Self>,
        unit: u8,
        model: &str,
        disk: Option<&Bound<'py, PyAny>>,
        rom: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<()> {
        slf.py()
            .import("vagrant_moses.drive")?
            .getattr("attach")?
            .call1((slf, unit, model, disk, rom))?;
        Ok(())
    }

    /// Put a drive on the serial bus: `model`'s `rom` as `unit`, its media as
    /// `vagrant_moses._core.Drive` takes them.
    #[pyo3(signature = (model, rom, unit, media=None))]
    fn _attach_drive(
        &self,
        model: &str,
        rom: &[u8],
        unit: u8,
        media: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let _claims = self.claim()?;
        // SAFETY: claimed above, so no run holds the bus.
        let (bus, units) = unsafe { (&mut *self.bus.get(), &mut *self.units.get()) };
        if units.contains(&unit) {
            return Err(PyValueError::new_err(format!("unit {unit} is attached")));
        }
        let d = match media {
            Some(m) => drive::build(model, rom, unit, m, &[])?,
            None => moses_core::drive::Drive::new(drive::model_of(model)?, rom, unit, None)
                .map_err(PyValueError::new_err)?,
        };
        let video = if self.ntsc { NTSC } else { PAL };
        let (hz, quantum) = (video.clock_hz.into(), video.cycles_per_frame().into());
        let rise = f64::from_bits(self.bus_rise.load(std::sync::atomic::Ordering::Relaxed));
        let next = match bus.take() {
            Some(b) => b.with(Box::new(d)),
            None => moses_core::bus::Bus::with_rise(hz, vec![Box::new(d)], quantum, rise),
        }
        .map_err(PyRuntimeError::new_err)?;
        *bus = Some(next);
        units.push(unit);
        Ok(())
    }

    /// Released CLK, DATA and SRQ on the serial bus read low `rise_us` more, for every
    /// source, now and on drives attached later.
    #[pyo3(signature = (rise_us=0.0))]
    fn set_bus(&self, rise_us: f64) -> PyResult<()> {
        if !(rise_us.is_finite() && rise_us >= 0.0) {
            return Err(PyValueError::new_err(format!("a rise of {rise_us} us")));
        }
        let _claims = self.claim()?;
        self.bus_rise
            .store(rise_us.to_bits(), std::sync::atomic::Ordering::Relaxed);
        // SAFETY: claimed above, so no run holds the bus.
        if let Some(b) = unsafe { &mut *self.bus.get() } {
            b.set_rise(rise_us);
        }
        Ok(())
    }

    /// The serial bus's rise time in microseconds.
    #[getter]
    fn bus_rise_us(&self) -> f64 {
        f64::from_bits(self.bus_rise.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The unit numbers of the drives attached, in the order attached.
    #[getter]
    fn drives(&self) -> Vec<u16> {
        // SAFETY: read under the GIL; only an attach, under its claim, changes it.
        unsafe { &*self.units.get() }
            .iter()
            .map(|&u| u.into())
            .collect()
    }

    /// The serial bus lines held low now, one bit per line number (`vagrant_moses.iec`).
    #[getter]
    fn iec_low(&self) -> PyResult<u32> {
        let core = self.core()?;
        // SAFETY: as for `drives`.
        Ok(match unsafe { &*self.bus.get() } {
            Some(bus) => bus.low(core),
            None => moses_core::bus::held(core.s.cia[1].pa_pins()),
        })
    }

    /// `n` bytes of drive `unit`'s memory from `addr`, as its CPU reads them.
    fn drive_read<'py>(
        &self,
        py: Python<'py>,
        unit: u8,
        addr: u16,
        n: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let d = self.attached(unit)?;
        let bytes: Vec<u8> = (0..n)
            .map(|i| d.peek(addr.wrapping_add(i as u16)))
            .collect();
        Ok(PyBytes::new(py, &bytes))
    }

    /// Write `data` into drive `unit`'s memory from `addr`.
    fn drive_write(&self, unit: u8, addr: u16, data: &[u8]) -> PyResult<()> {
        let d = self.attached(unit)?;
        for (i, &v) in data.iter().enumerate() {
            d.poke(addr.wrapping_add(i as u16), v);
        }
        Ok(())
    }

    /// Set the CPU registers `(pc, a, x, y, sp, p)` of `unit`: 0 the C64, 8.. the drive on
    /// that unit. On the C64 a run from a decode decodes again at the new `pc`, and no
    /// register is held as a copy of a byte of memory.
    fn monitor_set_regs(&self, unit: u8, regs: (u16, u8, u8, u8, u8, u8)) -> PyResult<()> {
        let cpu = if unit == 0 {
            let core = self.core()?;
            core.monitor_edit();
            core.forget_regs();
            &mut core.cpu
        } else {
            self.attached(unit)?.cpu_mut()
        };
        (cpu.pc, cpu.a, cpu.x, cpu.y, cpu.sp) = (regs.0, regs.1, regs.2, regs.3, regs.4);
        cpu.set_p(regs.5);
        Ok(())
    }

    /// Drive `unit`'s PC, A, X, Y, SP, P and cycle count.
    fn drive_cpu(&self, unit: u8) -> PyResult<(u16, u8, u8, u8, u8, u8, u64)> {
        let c = self.attached(unit)?.cpu();
        Ok((c.pc, c.a, c.x, c.y, c.sp, c.p(), c.cycles))
    }

    fn _monitor_insert(&self, unit: u8, media: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        drive::insert(self.stopping(unit)?, media)
    }

    /// Drive `unit`'s disk as `vagrant_moses._core.Drive.disk` gives it.
    fn _drive_disk<'py>(&self, py: Python<'py>, unit: u8) -> PyResult<drive::DiskOut<'py>> {
        Ok(drive::disk_out(py, self.attached(unit)?))
    }

    /// Drive `unit`'s WD1772 registers and counters (a 1581's), by name.
    fn drive_wd<'py>(&self, py: Python<'py>, unit: u8) -> PyResult<Bound<'py, PyDict>> {
        drive::wd_stats(PyDict::new(py), self.attached(unit)?)
    }

    /// Arm drive `unit`'s smc trace by per-opcode `table` (256 little-endian `u16`, as
    /// `smc_trace`'s) from its next instruction, in the call phase entered at `sp0` (None:
    /// its stack pointer now), `sentinel` not traced; a re-arm starts afresh.
    #[pyo3(signature = (unit, table, sentinel=moses_core::drive::RETURN_TRAP, sp0=None))]
    fn drive_smc_trace(
        &self,
        unit: u8,
        table: &Bound<'_, PyAny>,
        sentinel: u16,
        sp0: Option<u8>,
    ) -> PyResult<()> {
        let t = table16(table)?;
        let tr = self.attached(unit)?.smc_trace(t, sentinel);
        tr.sp0 = sp0.unwrap_or(tr.sp0);
        Ok(())
    }

    /// Enter `phase` (0 none, 2 call) of drive `unit`'s smc trace, entered at `sp0`.
    fn drive_smc_phase(&self, unit: u8, phase: u8, sp0: u8) -> PyResult<()> {
        let t = self.attached(unit)?.smc_tracer().ok_or_else(unarmed)?;
        (t.phase, t.sp0) = (phase, sp0);
        Ok(())
    }

    /// Drive `unit`'s smc trace facts, as `smc_trace_facts`.
    fn drive_smc_facts(&self, unit: u8) -> PyResult<FactsOut> {
        let f = self.attached(unit)?.smc_facts().ok_or_else(unarmed)?;
        Ok(facts_out(f))
    }

    /// Whether drive `unit`'s smc trace is armed.
    fn drive_smc_armed(&self, unit: u8) -> PyResult<bool> {
        Ok(self.attached(unit)?.smc_tracer().is_some())
    }

    /// Stop drive `unit`'s smc trace and drop what it gathered.
    fn drive_smc_disarm(&self, unit: u8) -> PyResult<()> {
        self.attached(unit)?.smc_disarm();
        Ok(())
    }

    /// Drive `unit`'s MFM disk as `vagrant_moses._core.Drive.mfm_disk` gives it.
    fn _drive_mfm_disk<'py>(
        &self,
        py: Python<'py>,
        unit: u8,
    ) -> PyResult<Option<drive::MfmOut<'py>>> {
        Ok(drive::mfm_out(py, self.attached(unit)?.mfm_disk()))
    }

    /// Run the C64 and its drives until the wired level of a serial line in `lines` changes
    /// from its level now, or the C64's next instruction starts on or after cycle `limit`.
    /// `lines` is a mask (one bit per `vagrant_moses.iec` line number) or line names.
    /// `(reason, cycle, levels)`: `"changed"`, `"stopped"` (a hook stopped the C64 first) or
    /// `"limit"`, the C64's cycle, and the lines
    /// low, one bit per line. The C64 stops at its first instruction start at or after the
    /// change, each drive before its first instruction starting there.
    fn run_until_lines(
        slf: &Bound<'_, Self>,
        lines: &Bound<'_, PyAny>,
        limit: i64,
    ) -> PyResult<(&'static str, i64, u32)> {
        let mask: u32 = slf
            .py()
            .import("vagrant_moses.drive")?
            .getattr("line_mask")?
            .call1((lines,))?
            .extract()?;
        let why = Self::run_bus(slf, Some(mask), Some(limit))?;
        let me = slf.get();
        let _claims = me.claim()?;
        // SAFETY: claimed above, so no run holds the core or the bus.
        let (core, bus) = unsafe { (&**me.core.get(), &*me.bus.get()) };
        let low = bus.as_ref().expect("a bus").low(core);
        let why = match why {
            Until::Changed => "changed",
            Until::Stopped => "stopped",
            Until::Limit => "limit",
        };
        Ok((why, core.start(), low))
    }

    /// Fetch the opcode at `pc` on the current cycle with these registers, between
    /// instructions: the I flag follows `p` and a pending interrupt is taken after it.
    #[pyo3(signature = (pc, a=0, x=0, y=0, sp=0xFF, p=0))]
    fn resume(&self, pc: u16, a: u8, x: u8, y: u8, sp: u8, p: u8) -> PyResult<()> {
        self.core()?.resume_here(pc, (a, x, y, sp, p));
        Ok(())
    }

    /// Arm the copy provenance recorder (docs/native.md, Copy provenance): from now the
    /// origins of A, X, Y and the stack bytes are tracked and the latest `limit` stores of a
    /// byte with an origin logged. A re-arm starts afresh.
    #[pyo3(signature = (limit=65536))]
    fn copies_arm(&self, limit: usize) -> PyResult<()> {
        self.core()?.s.cp = Some(Box::new(Copies::new(limit)));
        Ok(())
    }

    /// Disarm the copy provenance recorder, dropping its log.
    fn copies_disarm(&self) -> PyResult<()> {
        self.core()?.s.cp = None;
        Ok(())
    }

    #[getter]
    fn copies_armed(&self) -> PyResult<bool> {
        Ok(self.core()?.s.cp.is_some())
    }

    /// The copies logged, oldest first, as `Copy(cycle, pc, dst, src, chip, src_chip,
    /// under_io)`; `take` empties the log. Empty while disarmed.
    #[pyo3(signature = (take=false))]
    fn copies<'py>(&self, py: Python<'py>, take: bool) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let cls = machine_tuple(py, "Copy")?;
        let Some(c) = self.core()?.s.cp.as_deref_mut() else {
            return Ok(Vec::new());
        };
        let out = c
            .log
            .iter()
            .map(|e| {
                let (chip, src_chip) = (CHIPS[e.chip as usize], CHIPS[e.src_chip as usize]);
                cls.call1((
                    e.cycle,
                    e.pc,
                    e.dst,
                    e.src,
                    chip,
                    src_chip,
                    e.under_io(),
                    e.src_mapping,
                    e.dst_mapping,
                ))
            })
            .collect();
        if take {
            c.log.clear();
        }
        out
    }

    /// The copies the log dropped, oldest first, for want of room since it was armed.
    fn copies_dropped(&self) -> PyResult<u64> {
        Ok(self.core()?.s.cp.as_deref().map_or(0, |c| c.dropped))
    }

    /// Insert `tape` in the datasette at its start, every key up (docs/devices.md, Tape):
    /// TAP bytes, or pulses in cycles as `vagrant_moses.tape.as_pulses` takes them.
    fn insert_tape(&self, tape: &Bound<'_, PyAny>) -> PyResult<()> {
        let pulses = tape::pulses(tape, self.ntsc)?;
        self.core()?.insert_tape(pulses);
        Ok(())
    }

    /// Take the tape out; whether one was in.
    fn eject_tape(&self) -> PyResult<bool> {
        Ok(self.core()?.eject_tape().is_some())
    }

    /// Hold PLAY from the machine's cycle on.
    fn tape_play(&self) -> PyResult<()> {
        tape::press(self.core()?, moses_core::tape::Button::Play)
    }

    /// Hold RECORD (and PLAY) from the machine's cycle on.
    fn tape_record(&self) -> PyResult<()> {
        tape::press(self.core()?, moses_core::tape::Button::Record)
    }

    /// Release the keys (STOP) from the machine's cycle on.
    fn tape_stop(&self) -> PyResult<()> {
        tape::press(self.core()?, moses_core::tape::Button::Stop)
    }

    /// Wind to the start immediately and hold REWIND.
    fn tape_rewind(&self) -> PyResult<()> {
        tape::press(self.core()?, moses_core::tape::Button::Rewind)
    }

    /// Wind to the end immediately and hold FAST FORWARD.
    fn tape_forward(&self) -> PyResult<()> {
        tape::press(self.core()?, moses_core::tape::Button::Forward)
    }

    /// Seek to the start of pulse `pulse` (zero based), or `tape_length` for the end.
    /// The button, motor and write log are preserved.
    fn tape_seek(&self, pulse: i64) -> PyResult<()> {
        let core = self.core()?;
        if core.s.tape.is_none() {
            return Err(PyRuntimeError::new_err("no tape is inserted"));
        }
        if !usize::try_from(pulse).is_ok_and(|pos| core.tape_seek_at(pos, core.t)) {
            return Err(PyValueError::new_err(
                "pulse must be between 0 and tape_length",
            ));
        }
        Ok(())
    }

    /// The key held, `"stop"`, `"play"`, `"record"`, `"rewind"` or `"forward"`; `None` without a tape.
    #[getter]
    fn tape_button(&self) -> PyResult<Option<&'static str>> {
        Ok(self.core()?.s.tape.as_deref().map(|t| tape::name(t.button)))
    }

    /// The edges the tape has passed: the index of the pulse under the head; `None`
    /// without a tape.
    #[getter]
    fn tape_position(&self) -> PyResult<Option<usize>> {
        Ok(self.core()?.s.tape.as_deref().map(|t| t.pos))
    }

    /// The tape's pulses; `None` without a tape.
    #[getter]
    fn tape_length(&self) -> PyResult<Option<usize>> {
        Ok(self.core()?.s.tape.as_deref().map(|t| t.pulses().len()))
    }

    /// Whether `$01` runs the datasette's motor (bit 5 driven low or not driven).
    #[getter]
    fn tape_motor(&self) -> PyResult<bool> {
        let s = &self.core()?.s;
        Ok(moses_core::tape::motor_on(s.port_dir, s.port_data))
    }

    /// The write line's changes while recording, `(cycle, level)` oldest first; `take`
    /// empties the log. Empty without a tape.
    #[pyo3(signature = (take=false))]
    fn tape_written(&self, take: bool) -> PyResult<Vec<(i64, bool)>> {
        Ok(match self.core()?.s.tape.as_deref_mut() {
            Some(t) if take => std::mem::take(&mut t.written),
            Some(t) => t.written.clone(),
            None => Vec::new(),
        })
    }

    /// Arm the call-stack profiler afresh (docs/native.md, Call-stack profile): from the
    /// instruction to run next, the C64 CPU's cycles per routine and raster line.
    fn profile_arm(&self) -> PyResult<()> {
        self.core()?.profile_arm();
        Ok(())
    }

    /// Disarm the call-stack profiler, dropping its counts.
    fn profile_disarm(&self) -> PyResult<()> {
        self.core()?.s.pf = None;
        Ok(())
    }

    #[getter]
    fn profile_armed(&self) -> PyResult<bool> {
        Ok(self.core()?.s.pf.is_some())
    }

    /// The call-stack profile so far as a `vagrant_moses.profile.Profile` (`None` while
    /// disarmed); `take` zeroes the counts, keeping the routines and the shadow stack.
    #[pyo3(signature = (take=false))]
    fn profile<'py>(&self, py: Python<'py>, take: bool) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(p) = self.core()?.s.pf.as_deref_mut() else {
            return Ok(None);
        };
        let rs = &p.routines;
        let col = |f: &dyn Fn(&moses_core::profile::Routine) -> u64| {
            PyBytes::new(py, &le64(&rs.iter().map(f).collect::<Vec<_>>()))
        };
        let entries: Vec<u8> = rs.iter().flat_map(|r| r.entry.to_le_bytes()).collect();
        let kinds: Vec<u8> = rs.iter().map(|r| r.kind).collect();
        let mut edges: Vec<_> = p.edges.iter().map(|(&(a, b), &n)| (a, b, n)).collect();
        edges.sort_unstable();
        let edge_bytes: Vec<u8> = edges
            .iter()
            .flat_map(|&(a, b, n)| {
                [&a.to_le_bytes()[..], &b.to_le_bytes(), &n.to_le_bytes()].concat()
            })
            .collect();
        let stack: Vec<u8> = p.stack().iter().flat_map(|r| r.to_le_bytes()).collect();
        let args = (
            p.cycles(),
            (
                PyBytes::new(py, &entries),
                PyBytes::new(py, &kinds),
                col(&|r| r.calls),
                col(&|r| r.self_cycles),
                PyBytes::new(py, &le64(&p.totals())),
                col(&|r| r.stalls),
            ),
            PyBytes::new(py, &edge_bytes),
            PyBytes::new(py, &le64(&p.raster)),
            PyBytes::new(py, &le64(&p.by_line)),
            PyBytes::new(py, &stack),
        );
        let out = py
            .import("vagrant_moses.profile")?
            .getattr("build")?
            .call1(args)?;
        if take {
            p.clear();
        }
        Ok(Some(out))
    }

    /// Arm the SMC recorder over the lift-time whole-address-space `image` with the per-opcode `table`
    /// (256 bytes, `vagrant_moses.smc.opcode_table`); a re-arm starts afresh.
    #[pyo3(signature = (image, table, banked=true))]
    fn smc_arm(
        &self,
        image: &Bound<'_, PyAny>,
        table: &Bound<'_, PyAny>,
        banked: bool,
    ) -> PyResult<()> {
        let base = self::image(&octets(image)?)?;
        let table: [u8; 256] = octets(table)?
            .try_into()
            .map_err(|_| PyValueError::new_err("the opcode table is 256 bytes"))?;
        self.core()?
            .arm(Box::new(Recorder::new(base, table, banked)));
        Ok(())
    }

    fn smc_disarm(&self) -> PyResult<()> {
        self.core()?.s.rec = None;
        Ok(())
    }

    #[getter]
    fn smc_armed(&self) -> PyResult<bool> {
        Ok(self.core()?.s.rec.is_some())
    }

    /// End the pre-lift phase: call 0 starts, under the bank bits now.
    fn smc_begin(&self) -> PyResult<()> {
        let core = self.core()?;
        let bits = core.s.bits;
        self.rec(core)?.begin(bits);
        Ok(())
    }

    fn smc_next_call(&self) -> PyResult<()> {
        self.rec(self.core()?)?.next_call();
        Ok(())
    }

    /// Index events by frame of `frame_cycles` from the next decode on.
    fn smc_frame_clock(&self, frame_cycles: i64) -> PyResult<()> {
        positive_frames(frame_cycles)?;
        self.rec(self.core()?)?.frame_clock(frame_cycles);
        Ok(())
    }

    #[getter]
    fn smc_call(&self) -> PyResult<i32> {
        Ok(self.rec(self.core()?)?.call)
    }

    /// `machine[addr] = value` as the host's own write: no instruction owns the byte, and a
    /// port write resets the bank-bit writer.
    fn smc_host_write(slf: &Bound<'_, Self>, addr: i64, value: i64) -> PyResult<()> {
        let me = slf.get();
        let core = me.core()?;
        let addr = (addr & 0xFFFF) as u16;
        me.rec(core)?;
        moses_core::calls::host_write(core, addr, byte(value)?);
        Self::port_hook(slf, core)
    }

    /// The first decode after this cycle stops the run and sets `smc_timed_out`.
    #[getter]
    fn smc_deadline(&self) -> PyResult<Option<i64>> {
        let d = self.rec(self.core()?)?.deadline;
        Ok((d != i64::MAX).then_some(d))
    }

    #[setter]
    fn set_smc_deadline(&self, cycle: Option<i64>) -> PyResult<()> {
        let r = self.rec(self.core()?)?;
        (r.deadline, r.timed_out) = (cycle.unwrap_or(i64::MAX), false);
        Ok(())
    }

    #[getter]
    fn smc_timed_out(&self) -> PyResult<bool> {
        Ok(self.rec(self.core()?)?.timed_out)
    }

    /// Attribute the last instruction's writes once a run is over.
    fn smc_finish(&self) -> PyResult<()> {
        let core = self.core()?;
        if let Some(mut r) = core.s.rec.take() {
            r.finish(&core.s, core.t);
            core.s.rec = Some(r);
        }
        Ok(())
    }

    /// `(writer, writer opcode, role, timing, mapping, first)` of each distinct event, in
    /// the order first seen.
    #[allow(clippy::type_complexity)]
    fn smc_events(
        &self,
    ) -> PyResult<
        Vec<(
            &'static str,
            Option<u8>,
            &'static str,
            &'static str,
            &'static str,
            i64,
        )>,
    > {
        Ok(self
            .rec(self.core()?)?
            .events
            .iter()
            .map(|e| {
                let (w, op, role, timing, mapping) = e.fields();
                (
                    smc::WRITERS[w as usize],
                    op,
                    smc::ROLES[role as usize],
                    smc::TIMINGS[timing as usize],
                    smc::MAPPINGS[mapping as usize],
                    e.first,
                )
            })
            .collect())
    }

    /// `(count, sample)` of events the axes cannot express; the sample holds the first
    /// `(kind, addr, role, pc)`.
    #[allow(clippy::type_complexity)]
    fn smc_unclassified(
        &self,
    ) -> PyResult<(u64, Vec<(&'static str, u16, Option<&'static str>, u16)>)> {
        let r = self.rec(self.core()?)?;
        let sample = r
            .sample
            .iter()
            .map(|&(k, addr, role, pc)| {
                (
                    smc::UNCLASSIFIED[k as usize],
                    addr,
                    (k == smc::U_UNOWNED).then(|| smc::ROLES[role as usize]),
                    pc,
                )
            })
            .collect();
        Ok((r.unclassified, sample))
    }

    /// The last writer of each byte of `lo..=hi`: `WRITER` rows (`docs/native.md`), the
    /// writes made since the last decode attributed first.
    fn smc_writers<'py>(&self, py: Python<'py>, lo: u16, hi: u16) -> PyResult<Bound<'py, PyBytes>> {
        let core = self.core()?;
        let io = core.s.io;
        let r = self.settled(core)?;
        let mut out = Vec::with_capacity((hi.saturating_sub(lo) as usize + 1) * 12);
        for a in lo..=hi {
            let (kind, pc, op, t) = r.mapped_writer(a, io);
            out.extend(t.to_le_bytes());
            out.extend(pc.to_le_bytes());
            out.extend([op, kind]);
        }
        Ok(PyBytes::new(py, &out))
    }

    /// Log the writes to `lo..=hi` from now, the latest `limit` kept; the log's index.
    fn smc_watch(&self, lo: u16, hi: u16, limit: usize) -> PyResult<usize> {
        if lo > hi {
            return Err(PyValueError::new_err("the watched range is empty"));
        }
        Ok(self.rec(self.core()?)?.watch(lo, hi, limit))
    }

    fn smc_bus_watch(&self, lo: u16, hi: u16, limit: usize) -> PyResult<usize> {
        if lo > hi {
            return Err(PyValueError::new_err("the watched range is empty"));
        }
        Ok(self.rec(self.core()?)?.bus_watch(lo, hi, limit))
    }

    /// Watch log `i`'s writes as `WRITE` rows, emptied, and how many were dropped so far.
    fn smc_watch_take<'py>(
        &self,
        py: Python<'py>,
        i: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, u64)> {
        let w = self
            .settled(self.core()?)?
            .watches
            .get_mut(i)
            .ok_or_else(|| PyValueError::new_err("no such watch"))?;
        let mut out = Vec::with_capacity(w.log.len() * 17);
        for (t, addr, pc, value, old, op, kind, target) in w.log.drain(..) {
            out.extend(t.to_le_bytes());
            out.extend(addr.to_le_bytes());
            out.extend(pc.to_le_bytes());
            out.extend([value, old, op, kind, target]);
        }
        Ok((PyBytes::new(py, &out), w.dropped))
    }

    /// Arm the recorder's trace: per-opcode `table` (256 little-endian `u16`), calls returning
    /// to `sentinel`, the I/O accesses at `lo..hi` logged, RAM changes from now; `facts`
    /// false keeps only the records; `cycles` keeps each logged access's cycle.
    #[pyo3(signature = (table, sentinel, lo, hi, facts=true, cycles=false))]
    #[allow(clippy::too_many_arguments)]
    fn smc_trace(
        &self,
        table: &Bound<'_, PyAny>,
        sentinel: u16,
        lo: u16,
        hi: u32,
        facts: bool,
        cycles: bool,
    ) -> PyResult<()> {
        let t = table16(table)?;
        let core = self.core()?;
        let mut tr = Tracer::new(t, sentinel, lo, hi, &core.s.ram);
        (tr.facts, tr.cycles) = (facts, cycles);
        self.rec(core)?.tracer = Some(Box::new(tr));
        Ok(())
    }

    /// Arm the recorder's interrupt-driven main-context scan: per-opcode `table` (256
    /// little-endian `u16`), the `sentinel` not counted.
    fn smc_scan(&self, table: &Bound<'_, PyAny>, sentinel: u16) -> PyResult<()> {
        let t = table16(table)?;
        self.rec(self.core()?)?.scan = Some(Box::new(Scan::new(t, sentinel)));
        Ok(())
    }

    /// Start the scan at the next decode, frames of `frame_cycles`.
    fn smc_scan_start(&self, frame_cycles: i64) -> PyResult<()> {
        positive_frames(frame_cycles)?;
        self.scan(self.core()?)?.start(frame_cycles);
        Ok(())
    }

    /// `(vector, insns, busy frame)`: `(port bits, $0314, $FFFE)` at the first decode or None,
    /// the main context's instructions counted and the frame of the first busy one or None.
    #[allow(clippy::type_complexity)]
    fn smc_scan_result(&self) -> PyResult<(Option<(u8, u16, u16)>, u64, Option<i64>)> {
        let sc = self.scan(self.core()?)?;
        Ok((sc.vector, sc.insns, sc.busy))
    }

    /// Enter `phase` (0 none, 1 init, 2 call) with the call's entry stack pointer `sp0`.
    fn smc_trace_phase(&self, phase: u8, sp0: u8) -> PyResult<()> {
        let t = self.tracer(self.core()?)?;
        (t.phase, t.sp0) = (phase, sp0);
        Ok(())
    }

    /// Close the phase: `(log, idx, vals, cycles)`, the window's I/O accesses `(addr, value,
    /// write)` in order, the RAM changed since the previous record (`idx` little-endian `u16`)
    /// and the accesses' cycles (little-endian `u64`; empty unless the trace keeps them).
    #[allow(clippy::type_complexity)]
    fn smc_trace_snap<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Vec<(u16, u8, bool)>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let core = self.core()?;
        let mut t = self.rec(core)?.tracer.take();
        let r = t.as_deref_mut().map(|t| t.snap(&core.s));
        self.rec(core)?.tracer = t;
        let r = r.ok_or_else(|| PyRuntimeError::new_err("the trace is not armed"))?;
        Ok((
            r.log,
            PyBytes::new(py, &le16(&r.idx)),
            PyBytes::new(py, &r.vals),
            PyBytes::new(py, &le64(&r.cycles)),
        ))
    }

    /// `(starts, edges, writes, page1, heights, banks, fetches, accesses, entries)` of the
    /// calls, ascending.
    fn smc_trace_facts(&self) -> PyResult<FactsOut> {
        Ok(facts_out(self.tracer(self.core()?)?.facts()))
    }

    /// Start a new mapped operand log, optionally sampling a cell before a PC.
    #[pyo3(signature = (sample=None))]
    fn smc_operands(&self, sample: Option<(u16, u16)>) -> PyResult<()> {
        let tr = self.tracer(self.core()?)?;
        if !tr.facts {
            return Err(PyValueError::new_err("operand trace requires facts"));
        }
        let mut ops = Box::<Operands>::default();
        ops.sample = sample;
        tr.operands = Some(ops);
        Ok(())
    }

    /// Mapped fetches, values, indexed pairs and requested cell samples.
    #[allow(clippy::type_complexity)]
    fn smc_operand_facts(
        &self,
    ) -> PyResult<(
        Vec<(u16, u16, u8)>,
        Vec<Operand>,
        Vec<Pair>,
        Vec<(u16, Option<u8>)>,
    )> {
        let ops = self
            .tracer(self.core()?)?
            .operands
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("operand trace not armed"))?;
        Ok((
            ops.fetches.iter().copied().collect(),
            ops.values.iter().copied().collect(),
            ops.bases.iter().copied().collect(),
            ops.sampled.iter().copied().collect(),
        ))
    }

    /// Arm the native call queue: `queue` holds 4 bytes per call, `(phase, pc lo, pc hi, a)`
    /// (phase 1 init, 2 call); the sentinel at `sentinel` traps with no Python hook, closing
    /// the returning call's record and starting the next. `ports` are the `$01` values stored
    /// before an init and a call (None: left alone), `call_cycles` (0: none) each call's cycle
    /// limit, `times` (default: once each) how many calls back to back each queued call makes,
    /// `budget` `(unit cycles, unit insns, song cycles, song insns)` (0: none; the unit cycles
    /// default to `call_cycles`).
    #[pyo3(signature = (queue, sentinel, init_port=None, call_port=None, call_cycles=0, times=None, budget=None))]
    #[allow(clippy::too_many_arguments)]
    fn smc_calls(
        &self,
        queue: &Bound<'_, PyAny>,
        sentinel: u16,
        init_port: Option<u8>,
        call_port: Option<u8>,
        call_cycles: i64,
        times: Option<Vec<u64>>,
        budget: Option<(u64, u64, u64, u64)>,
    ) -> PyResult<()> {
        let q = octets(queue)?;
        if q.len() % 4 != 0 {
            return Err(PyValueError::new_err("the queue holds 4 bytes per call"));
        }
        let times = match times {
            Some(t) if t.len() != q.len() / 4 => {
                return Err(PyValueError::new_err("one count per queued call"));
            }
            Some(t) => t,
            None => vec![1; q.len() / 4],
        };
        let mut calls = Vec::with_capacity(q.len() / 4);
        for (c, n) in q.as_chunks::<4>().0.iter().zip(times) {
            if !(1..=2).contains(&c[0]) {
                return Err(PyValueError::new_err(
                    "a call's phase is 1 (init) or 2 (call)",
                ));
            }
            calls.push(((c[0], u16::from_le_bytes([c[1], c[2]]), c[3]), n));
        }
        let core = self.core()?;
        let ports = [init_port, call_port];
        let mut b = budget_of(budget);
        if b.unit_cycles == 0 {
            b.unit_cycles = call_cycles.max(0) as u64;
        }
        let r = self.rec(core)?;
        r.meter(b, sentinel);
        (r.calls, r.frames) = (Some(Box::new(Calls::new(calls, ports, sentinel))), None);
        trap_at(core, sentinel);
        Ok(())
    }

    /// The queued calls not yet started.
    #[getter]
    fn smc_calls_left(&self) -> PyResult<u64> {
        Ok(self.calls(self.core()?)?.left())
    }

    /// Close the open record once the run is over: halted on a jam, else out of cycles.
    fn smc_calls_close(&self) -> PyResult<()> {
        let core = self.core()?;
        let mut c = self.rec(core)?.calls.take();
        if let Some(c) = c.as_deref_mut() {
            let halt = if core.jammed { HALT_JAM } else { HALT_CYCLES };
            c.snap(core, halt);
        }
        self.rec(core)?.calls = c;
        Ok(())
    }

    /// The interrupts taken inside the calls' records, as `EVENT` bytes (`Frames` in
    /// `docs/native.md`).
    fn smc_calls_events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(
            py,
            &event_bytes(&self.calls(self.core()?)?.records),
        ))
    }

    /// :meth:`smc_calls_take` and the events taken with the records.
    fn smc_calls_take_all<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let calls = self.calls(self.core()?)?;
        let r = std::mem::take(&mut calls.records);
        let mut out = packed(py, &r);
        out.push(PyBytes::new(py, &event_bytes(&r)));
        Ok(out)
    }

    /// `(origin, meta, log, log_end, idx, vals, delta_end)` of the records (`Calls` in
    /// `docs/native.md`), as bytes: `meta` 7 per record, `log` 4 per access, `idx` `u16`
    /// and the ends `u64`, little-endian.
    fn smc_calls_records<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        Ok(packed(py, &self.calls(self.core()?)?.records))
    }

    /// :meth:`smc_calls_records`, emptied: the next record's changes are against `origin`, the
    /// RAM the last record taken left.
    fn smc_calls_take<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let calls = self.calls(self.core()?)?;
        Ok(packed(py, &std::mem::take(&mut calls.records)))
    }

    /// `(entry_sp, entry_port)`: the `(pc, sp)` and `(pc, port dir, port data)` call entries,
    /// ascending.
    #[allow(clippy::type_complexity)]
    fn smc_calls_entries(&self) -> PyResult<(Vec<(u16, u8)>, Vec<(u16, u8, u8)>)> {
        Ok(self.calls(self.core()?)?.entry.sorted())
    }

    /// Arm the interrupt frame recorder (the trace must be armed): handlers return to
    /// `sentinel`, units are limited by `budget` `(unit cycles, unit insns, song cycles, song
    /// insns)` (0: none).
    #[pyo3(signature = (sentinel, budget=None))]
    fn smc_frames(&self, sentinel: u16, budget: Option<(u64, u64, u64, u64)>) -> PyResult<()> {
        let core = self.core()?;
        let r = self.rec(core)?;
        if r.tracer.is_none() {
            return Err(PyRuntimeError::new_err("the trace is not armed"));
        }
        r.meter(budget_of(budget), sentinel);
        (r.frames, r.calls) = (Some(Box::new(Frames::new(sentinel))), None);
        trap_at(core, sentinel);
        Ok(())
    }

    /// Stop recording frames: a frame still open is closed as halted when the run jammed or a
    /// limit stopped it, else dropped. The closed frames stay to be taken.
    fn smc_frames_close(&self) -> PyResult<()> {
        let core = self.core()?;
        let mut f = self.rec(core)?.frames.take();
        let Some(fr) = f.as_deref_mut() else {
            return Err(PyRuntimeError::new_err("the frame recorder is not armed"));
        };
        if core.jammed || self.rec(core)?.cause != STOP_NONE {
            fr.cut(core);
        } else {
            fr.discard(core);
        }
        fr.live = false;
        self.rec(core)?.frames = f;
        (core.watch, core.trap_set) = (Watch::none(), false);
        Ok(())
    }

    /// The closed frames' `(origin, meta, log, log_end, idx, vals, delta_end, entries,
    /// events)`, emptied.
    fn smc_frames_take<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        Ok(chunk_bytes(py, self.frames(self.core()?)?))
    }

    /// `(image, dirty, foreign, open, closed)`: the RAM at the first entry (None before it),
    /// whether RAM outside page 1 changed between frames, the kinds taken outside any frame
    /// (bit `k`: kind `k`, 4 BRK), whether a frame is open and how many have closed.
    #[allow(clippy::type_complexity)]
    fn smc_frames_state<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Option<Bound<'py, PyBytes>>, bool, u8, bool, u64)> {
        let f = self.frames(self.core()?)?;
        Ok((
            f.image.as_deref().map(|i| PyBytes::new(py, i)),
            f.dirty,
            f.foreign,
            f.open(),
            f.closed,
        ))
    }

    /// `(entry_sp, entry_port)` of the handler entries, ascending.
    #[allow(clippy::type_complexity)]
    fn smc_frames_entries(&self) -> PyResult<(Vec<(u16, u8)>, Vec<(u16, u8, u8)>)> {
        Ok(self.frames(self.core()?)?.entry.sorted())
    }

    /// The first limit that stopped the run, an index of `STOPS` (`jam` when the CPU
    /// jammed with no limit hit).
    #[getter]
    fn smc_outcome(&self) -> PyResult<u8> {
        let core = self.core()?;
        let cause = self.rec(core)?.cause;
        Ok(if cause == STOP_NONE && core.jammed {
            STOP_JAM
        } else {
            cause
        })
    }
}

/// A SID's register log, bus-value model and chip.
///
/// Writes are logged natively. A read of `$19-$1C` is answered by a libresidfp chip of `model`
/// clocked lazily to the read's cycle, or by `on_read(cycle, reg)` when one is given; every
/// other read is the decaying bus value.
#[pyclass(module = "vagrant_moses._core", name = "NativeSid", frozen)]
pub struct NativeSid {
    shared: Arc<SidShared>,
    on_read: Py<PyAny>,
    owner: Owner,
    model: String,
}

impl NativeSid {
    #[allow(clippy::mut_from_ref)]
    fn state(&self) -> PyResult<&mut SidState> {
        self.owner.check()?;
        // SAFETY: GIL held and the owner check refuses a thread but the running machine's.
        Ok(unsafe { self.shared.state() })
    }
}

#[pymethods]
impl NativeSid {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.on_read)
    }

    #[new]
    #[pyo3(signature = (model, on_read=None, rows=true, pc=false, source=false))]
    fn new(
        py: Python<'_>,
        model: &str,
        on_read: Option<Py<PyAny>>,
        rows: bool,
        pc: bool,
        source: bool,
    ) -> PyResult<Self> {
        if !matches!(model, "6581" | "8580") {
            return Err(PyValueError::new_err("model must be '6581' or '8580'"));
        }
        let is_8580 = model == "8580";
        let shared: SidShared = match on_read {
            Some(_) => SidState::new(is_8580),
            None => SidState::with_chip(is_8580),
        }
        .into();
        let on_read = on_read.unwrap_or_else(|| py.None());
        // SAFETY: the state is not shared yet.
        let state = unsafe { shared.state() };
        state.keep_rows = rows;
        state.pcs = (pc || source).then(Vec::new);
        state.sources = source.then(Vec::new);
        Ok(NativeSid {
            shared: Arc::new(shared),
            on_read,
            owner: Owner::default(),
            model: model.to_owned(),
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.model
    }

    #[pyo3(signature=(cycle,reg,value,pc=-1))]
    fn write(&self, cycle: i64, reg: i64, value: i64, pc: i32) -> PyResult<()> {
        self.state()?
            .write_at(cycle, (reg & 0x1F) as u8, byte(value)?, pc);
        Ok(())
    }

    fn read(&self, py: Python<'_>, cycle: i64, reg: i64) -> PyResult<u8> {
        let reg = (reg & 0x1F) as u8;
        if let Some(v) = self.state()?.peek(cycle, reg) {
            return Ok(v);
        }
        let v = byte(self.on_read.call1(py, (cycle, reg))?.extract(py)?)?;
        self.state()?.settle(cycle, v);
        Ok(v)
    }

    /// Writes as (cycle, register, value), with a fourth instruction PC if pc=True.
    fn drain_writes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let state = self.state()?;
        let writes = std::mem::take(&mut state.writes);
        if let Some(pcs) = &mut state.pcs {
            let rows = writes
                .into_iter()
                .zip(std::mem::take(pcs))
                .map(|((c, r, v), pc)| (c, r, v, pc));
            if let Some(sources) = &mut state.sources {
                let rows = rows
                    .zip(std::mem::take(sources))
                    .map(|((c, r, v, pc), addr)| (c, r, v, pc, addr));
                return Ok(PyList::new(py, rows)?.into_any());
            }
            return Ok(PyList::new(py, rows)?.into_any());
        }
        Ok(writes.into_pyobject(py)?.into_any())
    }

    /// Little-endian i64 fields in drain_writes order.
    fn drain_packed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let state = self.state()?;
        let mut b = Vec::with_capacity(
            state.writes.len()
                * if state.sources.is_some() {
                    40
                } else if state.pcs.is_some() {
                    32
                } else {
                    24
                },
        );
        for (i, &(c, r, v)) in state.writes.iter().enumerate() {
            for x in [c, i64::from(r), i64::from(v)] {
                b.extend(x.to_le_bytes());
            }
            if let Some(pcs) = &state.pcs {
                b.extend(i64::from(pcs[i]).to_le_bytes());
                if let Some(sources) = &state.sources {
                    b.extend(i64::from(sources[i]).to_le_bytes());
                }
            }
        }
        state.clear_writes();
        Ok(PyBytes::new(py, &b))
    }

    /// The writes since the last drain that changed their register, as `sidtrace` logs them.
    fn drain_rows(&self) -> PyResult<Vec<(i64, u8, u8)>> {
        Ok(std::mem::take(&mut self.state()?.rows))
    }

    #[getter]
    fn last<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.state()?.last))
    }

    /// Whether a libresidfp chip answers `$19-$1C` (no `on_read` was given).
    #[getter]
    fn chip(&self) -> PyResult<bool> {
        Ok(self.state()?.chip.is_some())
    }

    /// Writes the chip has queued and not yet clocked in (0 without a chip).
    #[getter]
    fn pending(&self) -> PyResult<usize> {
        Ok(self.state()?.chip.as_ref().map_or(0, |c| c.pending()))
    }

    /// Everything a later read can depend on at `cycle`, as canonical bytes (see docs/devices.md).
    fn state_bytes<'py>(&self, py: Python<'py>, cycle: i64) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.state()?.canon(cycle)))
    }
}

/// Host accesses `(dt, addr, act)` as the device takes them.
fn host_ops(ops: Option<Vec<(i64, u16, Bound<'_, PyAny>)>>) -> PyResult<Vec<device::HostOp>> {
    ops.unwrap_or_default()
        .into_iter()
        .map(|(dt, addr, act)| {
            let act = if act.is_none() {
                device::Act::Read
            } else if let Ok(v) = act.extract::<u8>() {
                device::Act::Write(v)
            } else {
                match act.extract::<String>()?.as_str() {
                    "inc" => device::Act::Inc,
                    "dec" => device::Act::Dec,
                    "asl" => device::Act::Asl,
                    "lsr" => device::Act::Lsr,
                    _ => {
                        return Err(PyValueError::new_err(
                            "act: None, a byte or inc/dec/asl/lsr",
                        ))
                    }
                }
            };
            Ok(device::HostOp { dt, addr, act })
        })
        .collect()
}

/// The destructor of a `jennings.device.v1` capsule: drops the exported device in its context.
unsafe extern "C" fn drop_device(capsule: *mut ffi::PyObject) {
    let ctx = ffi::PyCapsule_GetContext(capsule);
    if !ctx.is_null() {
        drop(Box::from_raw(ctx as *mut jennings_core::device::Exported));
    }
}

/// Trap at `sentinel` alone.
fn trap_at(core: &mut Core, sentinel: u16) {
    let mut set = AddrSet::default();
    set.insert(sentinel);
    (core.watch, core.trap_set) = (Watch::Set(set.into()), true);
}

fn budget_of(b: Option<(u64, u64, u64, u64)>) -> Budget {
    let (unit_cycles, unit_insns, song_cycles, song_insns) = b.unwrap_or_default();
    Budget {
        unit_cycles,
        unit_insns,
        song_cycles,
        song_insns,
    }
}

fn event_bytes(r: &Records) -> Vec<u8> {
    let mut out = Vec::with_capacity(r.events.len() * EVENT_BYTES);
    r.events.iter().for_each(|e| out.extend(e.bytes()));
    out
}

/// A frame chunk as `packed` records, then the entry rows and the events.
fn chunk_bytes<'py>(py: Python<'py>, f: &mut Frames) -> Vec<Bound<'py, PyBytes>> {
    let c = f.take();
    let mut out = packed(py, &c.records);
    let mut rows = Vec::with_capacity(c.entries.len() * ROW_BYTES);
    c.entries.iter().for_each(|e| rows.extend(e.bytes()));
    out.push(PyBytes::new(py, &rows));
    out.push(PyBytes::new(py, &event_bytes(&c.records)));
    out
}

/// [`Facts`] as `smc_trace_facts` returns them, each edge `(pc, next)`.
type FactsOut = (
    Vec<u16>,
    Vec<(u16, u16)>,
    Vec<(u16, Vec<u8>)>,
    Vec<(u16, u16, u16)>,
    Vec<(u16, Vec<i16>)>,
    Vec<(u16, Vec<u16>)>,
    Vec<(u16, Vec<u8>)>,
    Vec<(u16, bool, Vec<u16>)>,
    Vec<(u16, Vec<u8>)>,
);

fn facts_out(f: Facts) -> FactsOut {
    let edges = f
        .edges
        .iter()
        .map(|&e| ((e >> 16) as u16, e as u16))
        .collect();
    (
        f.starts, edges, f.writes, f.page1, f.heights, f.banks, f.fetches, f.accesses, f.entries,
    )
}

fn unarmed() -> PyErr {
    PyRuntimeError::new_err("the trace is not armed")
}

fn le16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|i| i.to_le_bytes()).collect()
}

fn le64(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|i| i.to_le_bytes()).collect()
}

/// `Records` as the little-endian bytes `smc_calls_records` returns, then the logged
/// accesses' cycles.
fn packed<'py>(py: Python<'py>, r: &Records) -> Vec<Bound<'py, PyBytes>> {
    let log: Vec<u8> = r
        .log
        .iter()
        .flat_map(|&(a, v, w)| [a as u8, (a >> 8) as u8, v, w as u8])
        .collect();
    let meta: Vec<u8> = r.meta.concat();
    [
        &r.origin[..],
        &meta,
        &log,
        &le64(&r.log_end),
        &le16(&r.idx),
        &r.vals,
        &le64(&r.delta_end),
        &le64(&r.cycles),
    ]
    .iter()
    .map(|b| PyBytes::new(py, b))
    .collect()
}

fn to_watch(watch: &Bound<'_, PyAny>) -> PyResult<Watch> {
    if watch.is_instance_of::<WatchAll>() {
        return Ok(Watch::All);
    }
    let mut set = AddrSet::default();
    for a in watch.try_iter()? {
        set.insert((a?.extract::<i64>()? & 0xFFFF) as u16);
    }
    Ok(Watch::Set(set.into()))
}

/// A validated driver program (`vagrant_moses.program.Program.native()`).
#[pyclass(module = "vagrant_moses._core", name = "Code", frozen)]
pub struct Code(Arc<Prog>);

impl Code {
    fn of(obj: &Bound<'_, PyAny>) -> PyResult<Arc<Prog>> {
        if let Ok(c) = obj.cast::<Code>() {
            return Ok(Arc::clone(&c.get().0));
        }
        let c = obj.call_method0("native")?;
        Ok(Arc::clone(&c.cast::<Code>()?.get().0))
    }
}

fn src(kind: i64, v: i64) -> PyResult<Src> {
    match kind {
        0 => u32::try_from(v).map(Src::Imm).ok(),
        1 => u8::try_from(v).ok().map(Src::Reg),
        _ => None,
    }
    .ok_or_else(|| PyValueError::new_err(format!("bad operand ({kind}, {v})")))
}

fn pcset(obj: &Bound<'_, PyAny>) -> PyResult<AddrSet> {
    let mut set = AddrSet::default();
    for a in obj.try_iter()? {
        set.insert(
            u16::try_from(a?.extract::<i64>()?)
                .map_err(|_| PyValueError::new_err("a pc is 16 bits"))?,
        );
    }
    Ok(set)
}

/// Operand `i` of op `name`, narrowed to `T`.
fn operand<T: TryFrom<i64>>(name: &str, i: usize, v: i64) -> PyResult<T> {
    T::try_from(v).map_err(|_| PyValueError::new_err(format!("{name}: bad operand {i}")))
}

/// One op of `Program.code`: `(name, *operands)`.
fn op(t: &Bound<'_, PyTuple>, marker: Option<u16>) -> PyResult<Op> {
    let name: String = t.get_item(0)?.extract()?;
    let n = |i: usize| -> PyResult<i64> { t.get_item(i)?.extract() };
    let u = |i: usize| -> PyResult<u32> { operand(&name, i, n(i)?) };
    let b = |i: usize| -> PyResult<u8> { operand(&name, i, n(i)?) };
    let w = |i: usize| -> PyResult<u16> { operand(&name, i, n(i)?) };
    Ok(match name.as_str() {
        "KEYS" => Op::Keys([b(1)?, b(2)?, b(3)?, b(4)?, b(5)?, b(6)?, b(7)?, b(8)?]),
        "KEY" => Op::Key {
            row: b(1)?,
            col: b(2)?,
            down: n(3)? != 0,
        },
        "KEYR" => Op::KeyR {
            r: b(1)?,
            down: n(2)? != 0,
        },
        "RUN" => {
            let pcs = t.get_item(1)?;
            let (watch, target) = if pcs.is_none() {
                (Watch::All, Watch::All)
            } else {
                let target = pcset(&pcs)?;
                let mut watch = target.clone();
                if let Some(m) = marker {
                    watch.insert(m);
                }
                (Watch::Set(watch.into()), Watch::Set(target.into()))
            };
            let limit = if t.len() > 5 && n(5)? >= 0 {
                Some(src(n(5)?, n(6)?)?)
            } else {
                None
            };
            Op::Run {
                watch,
                target,
                n: src(n(2)?, n(3)?)?,
                here: n(4)? != 0,
                limit,
            }
        }
        "LD" => {
            let idx = n(3)?;
            Op::Ld {
                r: b(1)?,
                addr: w(2)?,
                idx: if idx < 0 { None } else { Some(b(3)?) },
                mode: b(4)?,
            }
        }
        "ALU" => {
            const ALU: [Alu; 10] = [
                Alu::Mov,
                Alu::Add,
                Alu::Sub,
                Alu::And,
                Alu::Or,
                Alu::Xor,
                Alu::Shl,
                Alu::Shr,
                Alu::Add8,
                Alu::Sub8,
            ];
            let op = *ALU
                .get(u(1)? as usize)
                .ok_or_else(|| PyValueError::new_err("bad ALU op"))?;
            Op::Alu {
                op,
                d: b(2)?,
                s: src(n(3)?, n(4)?)?,
            }
        }
        "CYC" => Op::Cyc {
            lo: b(1)?,
            hi: b(2)?,
        },
        "FRAMES" => Op::Frames(b(1)?),
        "BR" => {
            const COND: [Cond; 4] = [Cond::Eq, Cond::Ne, Cond::Lt, Cond::Ge];
            let cond = *COND
                .get(u(1)? as usize)
                .ok_or_else(|| PyValueError::new_err("bad condition"))?;
            Op::Br {
                cond,
                a: b(2)?,
                b: src(n(3)?, n(4)?)?,
                to: u(5)? as usize,
            }
        }
        "BIT7" => Op::Bit7 {
            r: b(1)?,
            set: n(2)? != 0,
            to: u(3)? as usize,
        },
        "JMP" => Op::Jmp(u(1)? as usize),
        "DJNZ" => Op::Djnz {
            r: b(1)?,
            to: u(2)? as usize,
        },
        "OUT" => Op::Out(b(1)?),
        "OUTMEM" => Op::OutMem {
            addr: w(1)?,
            len: w(2)?,
        },
        "HALT" => Op::Halt(src(n(1)?, n(2)?)?),
        _ => return Err(PyValueError::new_err(format!("unknown op {name}"))),
    })
}

#[pymethods]
impl Code {
    #[new]
    fn new(
        code: &Bound<'_, PyAny>,
        budget: u64,
        marker: Option<u16>,
        max_ops: u64,
    ) -> PyResult<Self> {
        let ops = code
            .try_iter()?
            .map(|t| op(t?.cast::<PyTuple>()?, marker))
            .collect::<PyResult<Vec<_>>>()?;
        Prog::new(ops, budget, marker, max_ops)
            .map(|p| Code(Arc::new(p)))
            .ok_or_else(|| PyValueError::new_err("a register or branch target is out of range"))
    }

    fn __len__(&self) -> usize {
        self.0.ops.len()
    }
}

static OUTCOME: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// `vagrant_moses.program.Outcome` of `o`.
fn outcome(py: Python<'_>, o: prog::Outcome) -> PyResult<Py<PyAny>> {
    let cls = OUTCOME.get_or_try_init(py, || {
        py.import("vagrant_moses.program")?
            .getattr("Outcome")
            .map(Bound::unbind)
    })?;
    cls.call1(
        py,
        (
            STATUSES[o.status as usize],
            o.code,
            o.cycle,
            o.frames,
            PyTuple::new(py, o.out)?,
        ),
    )
}

/// A zero-copy view of the RAM or the colour RAM (bytearray-like).
#[pyclass(module = "vagrant_moses._core", name = "Memory", frozen)]
pub struct Memory {
    machine: Py<Machine>,
    which: u8,
}

impl Memory {
    fn raw(&self) -> PyResult<(*mut u8, usize)> {
        let core = self.machine.get().core()?;
        Ok(match self.which {
            1 => (core.s.colour.as_mut_ptr(), 0x400),
            5 => {
                let reu = core
                    .s
                    .reu
                    .as_mut()
                    .ok_or_else(|| PyRuntimeError::new_err("the machine has no REU"))?;
                (reu.ram.as_mut_ptr(), reu.ram.len())
            }
            0 => (core.s.ram.as_mut_ptr(), 0x10000),
            k => (core.s.rom_mut(k as usize - 1).as_mut_ptr(), 0x10000),
        })
    }

    #[allow(clippy::mut_from_ref)]
    fn slice(&self) -> PyResult<&mut [u8]> {
        let (p, n) = self.raw()?;
        // SAFETY: the pointee is a boxed array the machine owns and `self` keeps alive.
        Ok(unsafe { std::slice::from_raw_parts_mut(p, n) })
    }
}

#[pymethods]
impl Memory {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.machine)
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.raw()?.1)
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let mem = self.slice()?;
        if let Ok(slice) = key.cast::<PySlice>() {
            let ind = slice.indices(mem.len() as isize)?;
            let out: Vec<u8> = (0..ind.slicelength).map(|i| mem[slot(&ind, i)]).collect();
            let bytes = PyBytes::new(py, &out);
            return Ok(py
                .import("builtins")?
                .getattr("bytearray")?
                .call1((bytes,))?
                .unbind());
        }
        let i = index(key.extract()?, mem.len())?;
        Ok(mem[i].into_pyobject(py)?.into_any().unbind())
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let mem = self.slice()?;
        if let Ok(slice) = key.cast::<PySlice>() {
            let ind = slice.indices(mem.len() as isize)?;
            let data = octets(value)?;
            if ind.slicelength != data.len() {
                return Err(PyValueError::new_err("cannot resize the memory"));
            }
            for (i, b) in data.into_iter().enumerate() {
                mem[slot(&ind, i)] = b;
            }
            return Ok(());
        }
        let i = index(key.extract()?, mem.len())?;
        mem[i] = byte(value.extract()?)?;
        Ok(())
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let (p, n) = slf.get().raw()?;
        // SAFETY: the view keeps `slf`, hence the machine and its boxed memory, alive.
        if unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), p as *mut c_void, n as _, 0, flags) }
            == -1
        {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }
}

/// The memory index of a slice's `i`th item.
fn slot(ind: &PySliceIndices, i: usize) -> usize {
    (ind.start + i as isize * ind.step) as usize
}

fn index(i: isize, len: usize) -> PyResult<usize> {
    let j = if i < 0 { i + len as isize } else { i };
    usize::try_from(j)
        .ok()
        .filter(|&j| j < len)
        .ok_or_else(|| PyIndexError::new_err("index out of range"))
}

/// The REU (`machine.reu`): its RAM and registers.
#[pyclass(module = "vagrant_moses._core", name = "Reu", frozen)]
pub struct Reu {
    machine: Py<Machine>,
}

impl Reu {
    fn get<T>(&self, f: impl FnOnce(&moses_core::reu::Reu) -> T) -> PyResult<T> {
        let core = self.machine.get().core()?;
        core.s
            .reu
            .as_deref()
            .map(f)
            .ok_or_else(|| PyRuntimeError::new_err("the REU is running a DMA cycle"))
    }
}

#[pymethods]
impl Reu {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.machine)
    }

    /// Enable DMA recording with a limit per take, or disable with zero.
    fn trace(&self, limit: usize) -> PyResult<()> {
        self.machine
            .get()
            .core()?
            .s
            .reu
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("REU unavailable"))?
            .trace(limit);
        Ok(())
    }

    /// Drain DMA transfers and the number dropped since the previous take.
    fn transfers(&self) -> PyResult<(Vec<moses_core::reu::Transfer>, usize)> {
        Ok(self
            .machine
            .get()
            .core()?
            .s
            .reu
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("REU unavailable"))?
            .take())
    }

    /// The expansion RAM (bytearray-like, zero-copy).
    #[getter]
    fn ram(&self, py: Python<'_>) -> PyResult<Py<Memory>> {
        Machine::view(self.machine.bind(py), 5)
    }

    /// Registers `$00-$0A` as `peek` reads them.
    #[getter]
    fn regs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let regs = self.get(|r| (0..REGS).map(|i| r.peek(i)).collect::<Vec<u8>>())?;
        Ok(PyBytes::new(py, &regs))
    }

    /// Set registers `$00-$0A` and their shadows as if long settled.
    fn seed(&self, regs: &Bound<'_, PyAny>) -> PyResult<()> {
        let regs: [u8; REGS as usize] = octets(regs)?
            .try_into()
            .map_err(|_| PyValueError::new_err(format!("the REU has {REGS} registers")))?;
        let s = &mut self.machine.get().core()?.s;
        s.reu
            .as_deref_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the REU is running a DMA cycle"))?
            .seed(&regs);
        s.reu_line();
        flush_events(self.machine.get())
    }

    /// Register `reg` without a read's side effects.
    fn peek(&self, reg: u8) -> PyResult<u8> {
        self.get(|r| r.peek(reg))
    }

    #[getter]
    fn size_kb(&self) -> PyResult<u32> {
        self.get(|r| r.size_kb)
    }

    #[getter]
    fn armed(&self) -> PyResult<bool> {
        self.get(|r| r.armed)
    }

    #[getter]
    fn busy(&self) -> PyResult<bool> {
        self.get(|r| r.busy)
    }

    #[getter]
    fn latch(&self) -> PyResult<u8> {
        self.get(|r| r.latch)
    }
}

/// The CPU registers (`machine.mpu`).
#[pyclass(module = "vagrant_moses._core", name = "Registers", frozen)]
pub struct Registers {
    machine: Py<Machine>,
}

macro_rules! registers {
    ($(($get:ident, $set:ident, $field:ident, $ty:ty, $mask:expr, $origin:expr)),*) => {
        #[pymethods]
        impl Registers {
            fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
                visit.call(&self.machine)
            }

            $(
                #[getter]
                fn $get(&self) -> PyResult<$ty> {
                    Ok(self.machine.get().core()?.cpu.$field)
                }

                #[setter]
                fn $set(&self, v: i64) -> PyResult<()> {
                    let core = self.machine.get().core()?;
                    core.cpu.$field = (v & $mask) as $ty;
                    let origin: Option<usize> = $origin;
                    if let (Some(i), Some(c)) = (origin, core.s.cp.as_deref_mut()) {
                        c.regs[i] = None;
                    }
                    Ok(())
                }
            )*

            /// Cycles of the instructions executed (`MPU.processorCycles`).
            #[getter]
            #[allow(non_snake_case)]
            fn processorCycles(&self) -> PyResult<u64> {
                Ok(self.machine.get().core()?.cpu.cycles)
            }

            #[setter]
            #[allow(non_snake_case)]
            fn set_processorCycles(&self, v: u64) -> PyResult<()> {
                self.machine.get().core()?.cpu.cycles = v;
                Ok(())
            }

            #[getter]
            fn p(&self) -> PyResult<u8> {
                Ok(self.machine.get().core()?.cpu.p())
            }

            #[setter]
            fn set_p(&self, v: i64) -> PyResult<()> {
                self.machine.get().core()?.cpu.set_p((v & 0xFF) as u8);
                Ok(())
            }
        }
    };
}

registers!(
    (pc, set_pc, pc, u16, 0xFFFF, None),
    (a, set_a, a, u8, 0xFF, Some(0)),
    (x, set_x, x, u8, 0xFF, Some(1)),
    (y, set_y, y, u8, 0xFF, Some(2)),
    (sp, set_sp, sp, u8, 0xFF, None)
);

/// View of a chip's registers and beam/timer state (`machine.vic`, `cia1`, `cia2`), with
/// the `seed_*` setters that align it with a live machine.
#[pyclass(module = "vagrant_moses._core", name = "Chip", frozen)]
pub struct Chip {
    machine: Py<Machine>,
    which: u8,
}

#[pymethods]
impl Chip {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.machine)
    }

    /// The register file as written (CIA: the register shadow).
    #[getter]
    fn regs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let core = self.machine.get().core()?;
        Ok(match self.which {
            0 => PyBytes::new(py, &core.s.vic.regs),
            n => PyBytes::new(py, &core.s.cia[n as usize - 1].regs),
        })
    }

    #[getter]
    fn raster_y(&self) -> PyResult<i32> {
        Ok(self.machine.get().core()?.s.vic.raster_y)
    }

    #[getter]
    fn line_cycle(&self) -> PyResult<i32> {
        Ok(self.machine.get().core()?.s.vic.line_cycle)
    }

    #[getter]
    fn irq_flags(&self) -> PyResult<u8> {
        Ok(self.machine.get().core()?.s.vic.irq_flags)
    }

    #[getter]
    fn irq_mask(&self) -> PyResult<u8> {
        Ok(self.machine.get().core()?.s.vic.irq_mask)
    }

    /// `(counter, latch)` of CIA timer `n` (0 = A, 1 = B).
    fn timer(&self, n: usize) -> PyResult<(u16, u16)> {
        self.cia_timer(n)?;
        let t = &self.machine.get().core()?.s.cia[self.which as usize - 1].t[n];
        Ok((t.timer, t.latch))
    }

    /// Set CIA timer `n`'s counter, latch and control register as if long running.
    fn seed_timer(&self, n: usize, counter: u16, latch: u16, control: u8) -> PyResult<()> {
        self.cia_timer(n)?;
        let s = &mut self.machine.get().core()?.s;
        s.cia[self.which as usize - 1].seed_timer(
            n,
            counter,
            latch,
            control,
            &mut s.sched,
            &mut s.ln,
        );
        Ok(())
    }

    /// Replace the CIA's ICR mask without raising or clearing the interrupt now.
    fn seed_icr(&self, mask: u8) -> PyResult<()> {
        self.cia()?.seed_icr(mask);
        Ok(())
    }

    /// Set the CIA's ICR data (bits 0-4) and interrupt output (bit 7) as if long settled.
    fn seed_flags(&self, flags: u8) -> PyResult<()> {
        self.cia()?;
        let s = &mut self.machine.get().core()?.s;
        s.cia[self.which as usize - 1].seed_flags(flags, &mut s.sched, &mut s.ln);
        flush_events(self.machine.get())
    }

    /// Set whether the VIC's frame has badlines, as DEN latched on the first DMA line.
    fn seed_bad_lines(&self, enabled: bool) -> PyResult<()> {
        self.vic_only()?;
        let s = &mut self.machine.get().core()?.s;
        s.vic.seed_bad_lines(enabled, &mut s.sched, &mut s.ln);
        flush_events(self.machine.get())
    }

    /// Set the VIC's `$D019` latch as if raised long ago; the line follows latch and mask.
    fn seed_irq(&self, flags: u8) -> PyResult<()> {
        self.vic_only()?;
        let s = &mut self.machine.get().core()?.s;
        s.vic.seed_irq(flags, &mut s.sched, &mut s.ln);
        flush_events(self.machine.get())
    }

    #[getter]
    fn icr_mask(&self) -> PyResult<u8> {
        Ok(self.cia()?.icr_mask())
    }

    /// Set the VIC's raster compare value as if latched long ago.
    fn seed_raster_compare(&self, line: u16) -> PyResult<()> {
        self.vic_only()?;
        let s = &mut self.machine.get().core()?.s;
        s.vic.seed_raster_compare(line, &mut s.sched, &mut s.ln);
        Ok(())
    }

    /// Put the beam so the next VIC clock is `cycle` of `line`.
    fn seed_beam(&self, line: i32, cycle: i32) -> PyResult<()> {
        self.vic_only()?;
        let s = &mut self.machine.get().core()?.s;
        if !s.vic.seed_beam(line, cycle, &mut s.sched, &mut s.ln) {
            return Err(PyValueError::new_err(format!(
                "beam ({line}, {cycle}) is off the raster"
            )));
        }
        Ok(())
    }
}

/// Deliver the events a seed call raised, as an access would.
fn flush_events(machine: &Machine) -> PyResult<()> {
    let mut host = machine.host();
    machine.core()?.s.flush(&mut host);
    host.err.map_or(Ok(()), Err)
}

impl Chip {
    fn cia(&self) -> PyResult<&mut moses_core::cia::Cia> {
        if self.which == 0 {
            return Err(PyValueError::new_err("not a CIA"));
        }
        Ok(&mut self.machine.get().core()?.s.cia[self.which as usize - 1])
    }

    fn cia_timer(&self, n: usize) -> PyResult<()> {
        if self.which == 0 || n > 1 {
            return Err(PyValueError::new_err("a CIA has timers 0 and 1"));
        }
        Ok(())
    }

    fn vic_only(&self) -> PyResult<()> {
        if self.which != 0 {
            return Err(PyValueError::new_err("not the VIC"));
        }
        Ok(())
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    drive::register(m)?;
    m.add_class::<Machine>()?;
    m.add_class::<Memory>()?;
    m.add_class::<Registers>()?;
    m.add_class::<Reu>()?;
    m.add_class::<Chip>()?;
    m.add_class::<NativeSid>()?;
    m.add_class::<Code>()?;
    m.add_class::<WatchAll>()?;
    m.add_class::<watch::PyWatch>()?;
    m.add_class::<watch::PyCopies>()?;
    m.add("WATCH_ALL", watch_all(m.py())?.clone_ref(m.py()))?;
    m.add("ACCESS_CHIPS", PyTuple::new(m.py(), CHIPS)?)?;
    m.add("NAMES", PyTuple::new(m.py(), NAMES)?)?;
    m.add("SOURCES", PyTuple::new(m.py(), SOURCES)?)?;
    m.add("STOPS", PyTuple::new(m.py(), STOPS)?)?;
    m.add("EVENT_BYTES", EVENT_BYTES)?;
    m.add("ENTRY_BYTES", ROW_BYTES)?;
    Ok(())
}
