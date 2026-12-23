//! `vagrant_moses._core.Drive`: a 1541, 1571 or 1581 on its own wires with the host end of
//! the bus (`moses_core::drive::standalone`), for `vagrant_moses.drive`.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, MutexGuard};

use moses_core::drive::hostprog::{self, HostOpts, HostRun, HostStop, Op};
use moses_core::drive::standalone::{Standalone, TICKS_US};
use moses_core::drive::wd1772::{self, MfmDisk};
use moses_core::drive::{Disk, Drive as Inner, DriveModel, Fault, Stop, Track, WdConfig};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// `(side, halftrack, cells, weak)` as Python passes a track.
pub type TrackArg<'py> = (u8, u8, Bound<'py, PyBytes>, Bound<'py, PyBytes>);
/// The tracks, rpm, seed, write protect, wander and index fraction of a disk as returned
/// to Python.
pub type DiskOut<'py> = (
    Vec<(u8, u8, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    f64,
    u64,
    bool,
    (f64, f64),
    f64,
);
/// `(tracks, rpm, index_fraction, seed, write_protect)` of an MFM disk, each track
/// `(cylinder, head, data, flags)`.
pub type MfmArg<'py> = (Vec<TrackArg<'py>>, f64, f64, u64, bool);
pub type MfmOut<'py> = (
    Vec<(u8, u8, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    f64,
    f64,
    u64,
    bool,
);

pub fn model_of(name: &str) -> PyResult<DriveModel> {
    match name {
        "1541" => Ok(DriveModel::D1541),
        "1571" => Ok(DriveModel::D1571),
        "1581" => Ok(DriveModel::D1581),
        _ => Err(PyValueError::new_err(format!(
            "unknown drive model {name:?}"
        ))),
    }
}

/// Where a host program stands (`Drive.run_host`), to read or resume from.
#[pyclass(module = "vagrant_moses._core", name = "HostState")]
#[derive(Clone)]
pub struct HostState {
    run: HostRun,
    clock_hz: u64,
}

#[pymethods]
impl HostState {
    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes: Vec<u8> = self.run.data.iter().map(|&w| w as u8).collect();
        PyBytes::new(py, &bytes)
    }

    #[getter]
    fn words(&self) -> Vec<u16> {
        self.run.data.clone()
    }

    #[getter]
    fn stamps(&self) -> Vec<u64> {
        self.run.stamps.clone()
    }

    #[getter]
    fn pc(&self) -> usize {
        self.run.pc
    }

    #[getter]
    fn acc(&self) -> u32 {
        self.run.acc
    }

    #[getter]
    fn cut_ops(&self) -> u64 {
        self.run.cut_ops
    }

    #[getter]
    fn held(&self) -> u32 {
        self.run.held
    }

    #[getter]
    fn mark(&self) -> i64 {
        self.run.mark
    }

    #[getter]
    fn h(&self) -> i64 {
        self.run.h
    }

    #[getter]
    fn polls(&self) -> u32 {
        self.run.polls
    }

    #[getter]
    fn h_us(&self) -> f64 {
        self.run.tick(self.run.h, self.clock_hz) as f64 / TICKS_US
    }

    #[getter]
    fn marks_us(&self) -> Vec<f64> {
        let hz = self.clock_hz;
        self.run
            .marks
            .iter()
            .map(|&m| self.run.tick(m, hz) as f64 / TICKS_US)
            .collect()
    }

    #[getter]
    fn last_poll(&self) -> i64 {
        self.run.last_poll
    }

    #[getter]
    fn last_poll_us(&self) -> f64 {
        self.run.tick(self.run.last_poll, self.clock_hz) as f64 / TICKS_US
    }

    #[getter]
    fn mark_us(&self) -> f64 {
        self.run.tick(self.run.mark, self.clock_hz) as f64 / TICKS_US
    }

    #[getter]
    fn releases(&self) -> Vec<u32> {
        self.run.releases.to_vec()
    }
}

fn host_stop(s: HostStop) -> &'static str {
    match s {
        HostStop::Done => "done",
        HostStop::Halted => "halted",
        HostStop::Budget => "budget",
        HostStop::Cut => "cut",
        HostStop::Limit => "limit",
        HostStop::Timeout => "timeout",
        HostStop::Late => "late",
        HostStop::Expect => "expect",
        HostStop::Match => "match",
    }
}

struct Bus(Standalone);

// SAFETY: the boxed wires keep their address and move with all connected drives.
// Only the bus mutex holder can reach them, including during host and peer runs.
unsafe impl Send for Bus {}

impl Deref for Bus {
    type Target = Standalone;

    fn deref(&self) -> &Standalone {
        &self.0
    }
}

impl DerefMut for Bus {
    fn deref_mut(&mut self) -> &mut Standalone {
        &mut self.0
    }
}

/// A drive on a standalone bus: the bus, shared with the drives joined to it, and its place.
#[pyclass(module = "vagrant_moses._core", name = "Drive")]
pub struct Drive {
    s: Arc<Mutex<Bus>>,
    i: usize,
}

struct DriveGuard<'a>(MutexGuard<'a, Bus>, usize);

impl Deref for DriveGuard<'_> {
    type Target = Inner;

    fn deref(&self) -> &Inner {
        &self.0.drives[self.1]
    }
}

impl DerefMut for DriveGuard<'_> {
    fn deref_mut(&mut self) -> &mut Inner {
        &mut self.0.drives[self.1]
    }
}

impl Drive {
    fn bus(&self) -> MutexGuard<'_, Bus> {
        self.s.lock().expect("drive bus")
    }

    fn inner(&self) -> DriveGuard<'_> {
        DriveGuard(self.bus(), self.i)
    }
}

/// Microseconds as ticks of a standalone bus, rounded.
fn tick_of(us: f64) -> PyResult<u64> {
    if !(us.is_finite() && us >= 0.0) {
        return Err(PyValueError::new_err(format!("a time of {us} us")));
    }
    Ok((us * TICKS_US).round() as u64)
}

/// The media and tunables a drive is built with beyond its model, ROM and unit.
#[derive(Default)]
pub struct MediaArgs<'py> {
    pub tracks: Option<Vec<TrackArg<'py>>>,
    pub rpm: Option<f64>,
    pub seed: Option<u64>,
    pub write_protect: Option<bool>,
    pub wander: Option<(f64, f64)>,
    pub index_fraction: Option<f64>,
    pub mfm: Option<MfmArg<'py>>,
    pub wd: Option<HashMap<String, i64>>,
}

fn item<'py, T: for<'a> FromPyObject<'a, 'py>>(
    d: &Bound<'py, PyDict>,
    k: &str,
) -> PyResult<Option<T>> {
    match d.get_item(k)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract().map_err(Into::into)?)),
        _ => Ok(None),
    }
}

impl<'py> MediaArgs<'py> {
    fn from_dict(d: &Bound<'py, PyDict>) -> PyResult<Self> {
        Ok(MediaArgs {
            tracks: item(d, "tracks")?,
            rpm: item(d, "rpm")?,
            seed: item(d, "seed")?,
            write_protect: item(d, "write_protect")?,
            wander: item(d, "wander")?,
            index_fraction: item(d, "index_fraction")?,
            mfm: item(d, "mfm")?,
            wd: item(d, "wd")?,
        })
    }

    /// The GCR disk of these media (no tracks: none given).
    fn gcr(&self) -> Disk {
        let d = Disk::default();
        Disk {
            tracks: self.tracks.iter().flatten().map(gcr_track).collect(),
            rpm: self.rpm.unwrap_or(d.rpm),
            wander: self.wander.unwrap_or(d.wander),
            seed: self.seed.unwrap_or(d.seed),
            write_protect: self.write_protect.unwrap_or(d.write_protect),
            index_fraction: self.index_fraction.unwrap_or(d.index_fraction),
        }
    }
}

/// Swap media on a running serial-bus drive without resetting the DOS CPU.
pub fn insert(drive: &mut Inner, media: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    let args = media
        .map(MediaArgs::from_dict)
        .transpose()?
        .unwrap_or_default();
    if drive.model() == DriveModel::D1581 && args.tracks.is_none() {
        drive.insert(args.mfm.map(mfm_in), true)
    } else if args.mfm.is_some() {
        return Err(PyValueError::new_err("MFM media needs a 1581"));
    } else {
        drive.insert_disk(args.gcr())
    }
    .map_err(PyValueError::new_err)
}

/// A drive of `model` with `media`.
pub fn build<'py>(
    model: &str,
    rom: &[u8],
    unit: u8,
    media: &Bound<'py, PyDict>,
    expansion: &[(u16, u16)],
) -> PyResult<Inner> {
    let m = MediaArgs::from_dict(media)?;
    let disk = m.tracks.is_some().then(|| m.gcr());
    let cfg = wd_config(m.wd.unwrap_or_default())?;
    Inner::with_media(
        model_of(model)?,
        rom,
        unit,
        disk,
        m.mfm.map(mfm_in),
        cfg,
        expansion,
    )
    .map_err(PyValueError::new_err)
}

fn gcr_track((side, ht, cells, weak): &TrackArg<'_>) -> ((u8, u8), Track) {
    let track = Track {
        cells: cells.as_bytes().to_vec(),
        weak: weak.as_bytes().to_vec(),
    };
    ((*side, *ht), track)
}

fn wd_config(kw: HashMap<String, i64>) -> PyResult<WdConfig> {
    let mut c = WdConfig::default();
    for (k, v) in kw {
        match k.as_str() {
            "chip" => c.chip = (v == 1770) as i64,
            "spinup" => c.spinup = v,
            "force_busy" => c.force_busy = v,
            "drq_lead" => c.drq_lead = v,
            "drq_window" => c.drq_window = v,
            "tr00" => c.tr00 = v,
            "outer_stop" => c.stops.0 = v,
            "inner_stop" => c.stops.1 = v,
            "busy_min" => c.busy_min = v,
            "ra_tail" => c.ra_tail = v,
            _ => return Err(PyValueError::new_err(format!("no WD1772 setting {k:?}"))),
        }
    }
    Ok(c)
}

pub fn mfm_in((tracks, rpm, index_fraction, seed, write_protect): MfmArg<'_>) -> MfmDisk {
    MfmDisk {
        tracks: tracks
            .iter()
            .map(|(c, h, d, f)| ((*c, *h), (d.as_bytes().to_vec(), f.as_bytes().to_vec())))
            .collect(),
        rpm,
        index_fraction,
        seed,
        write_protect,
    }
}

pub fn mfm_out<'py>(py: Python<'py>, d: Option<MfmDisk>) -> Option<MfmOut<'py>> {
    d.map(|d| {
        let tracks = d
            .tracks
            .iter()
            .map(|((c, h), (data, flags))| {
                (*c, *h, PyBytes::new(py, data), PyBytes::new(py, flags))
            })
            .collect();
        (tracks, d.rpm, d.index_fraction, d.seed, d.write_protect)
    })
}

/// The 1571 WD1770's registers and counters by the 1581's names; its status as read now.
fn wd1770_stats<'py>(out: Bound<'py, PyDict>, d: &Inner) -> PyResult<Bound<'py, PyDict>> {
    let w = d.wd1770();
    out.set_item("command", w.cmd)?;
    out.set_item("violations", w.violations)?;
    out.set_item("track", w.track)?;
    out.set_item("sector", w.sector)?;
    out.set_item("data", w.data)?;
    out.set_item("busy", w.busy as i64)?;
    out.set_item("status", w.peek(0, d.mech().index(d.cpu().cycles)))?;
    Ok(out)
}

/// The WD1772's registers and counters by name, its events run to the drive's cycle (the
/// 1571's WD1770 by the same names, the 1541 none).
pub fn wd_stats<'py>(out: Bound<'py, PyDict>, d: &mut Inner) -> PyResult<Bound<'py, PyDict>> {
    match d.model() {
        DriveModel::D1541 => return Ok(out),
        DriveModel::D1571 => return wd1770_stats(out, d),
        DriveModel::D1581 => {}
    }
    let w = &d.fdc_mut().w;
    for (k, v) in [
        ("cylinder", w.cyl),
        ("head", w.head),
        ("track", w.trk),
        ("sector", w.sec),
        ("data", w.dat),
        ("status", w.stat),
        ("command", w.cmd),
        ("busy", (w.stat & wd1772::BUSY != 0) as i64),
        ("motor", w.motor),
        ("write_protect", w.wp),
        ("changed", w.chg),
        ("pulses", w.pulses),
        ("bumps", w.bumps),
        ("inner_stops", w.inner),
        ("violations", w.viol),
        ("early", w.early),
        ("drq_slack", w.slack),
        ("drq_wait", w.wait),
    ] {
        out.set_item(k, v)?;
    }
    Ok(out)
}

/// The 1541/1571 mechanism's counters by name.
pub fn mech_stats<'py>(out: Bound<'py, PyDict>, d: &Inner) -> PyResult<Bound<'py, PyDict>> {
    let m = d.mech();
    out.set_item("bumps", m.bumps)?;
    out.set_item("inner_stops", m.inner_stops)?;
    out.set_item("underruns", m.underruns)?;
    out.set_item("writing", m.writing)?;
    out.set_item("wd_violations", d.wd1770().violations)?;
    Ok(out)
}

pub fn stop_name(s: Stop) -> &'static str {
    match s {
        Stop::Changed => "changed",
        Stop::Limit => "limit",
        Stop::Halted => "halted",
        Stop::Until => "until",
        Stop::Reached => "reached",
    }
}

#[pymethods]
impl Drive {
    #[new]
    #[pyo3(signature = (model, rom, unit=8, media=None, expansion=Vec::new(), trace=false,
                        rise_us=0.0, jitter_us=0.0, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &str,
        rom: &[u8],
        unit: u8,
        media: Option<&Bound<'_, PyDict>>,
        expansion: Vec<(u16, u16)>,
        trace: bool,
        rise_us: f64,
        jitter_us: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let d = match media {
            Some(m) => build(model, rom, unit, m, &expansion)?,
            None => Inner::with_expansion(model_of(model)?, rom, unit, None, &expansion)
                .map_err(PyValueError::new_err)?,
        };
        let mut s = Standalone::join(vec![d], rise_us.max(0.0)).map_err(PyValueError::new_err)?;
        s.set_jitter(0, jitter_us, seed)
            .map_err(PyValueError::new_err)?;
        s.set_trace(0, trace);
        Ok(Drive {
            s: Arc::new(Mutex::new(Bus(s))),
            i: 0,
        })
    }

    /// Put `drives`, each alone on its bus, on one bus from their cycle 0, the first leading,
    /// released lines rising for `rise_us`; each keeps its read jitter.
    #[staticmethod]
    fn join(drives: Vec<Bound<'_, Drive>>, rise_us: f64) -> PyResult<()> {
        if drives.len() > moses_core::iec::SLOTS as usize {
            return Err(PyValueError::new_err(format!(
                "{} drives on one bus",
                drives.len()
            )));
        }
        let mut peers = Vec::with_capacity(drives.len());
        for drive in &drives {
            let d = drive
                .try_borrow_mut()
                .map_err(|_| PyValueError::new_err("a drive given twice or in use"))?;
            if d.bus().drives.len() != 1 {
                return Err(PyValueError::new_err("a drive already on a shared bus"));
            }
            peers.push(d);
        }
        let mut inner = Vec::new();
        let mut jitter = Vec::new();
        for d in &peers {
            let mut s = d.bus();
            jitter.push(s.jitter(0));
            let mut drive = s.drives.pop().expect("single drive");
            drive.disconnect();
            inner.push(drive);
        }
        let mut bus = Standalone::join(inner, rise_us.max(0.0)).map_err(PyValueError::new_err)?;
        for (i, (us, seed)) in jitter.into_iter().enumerate() {
            bus.set_jitter(i, us, seed).map_err(PyValueError::new_err)?;
        }
        let bus = Arc::new(Mutex::new(Bus(bus)));
        for (i, mut d) in peers.into_iter().enumerate() {
            d.s = Arc::clone(&bus);
            d.i = i;
        }
        Ok(())
    }

    /// This drive's place on its bus, and how many drives the bus has.
    #[getter]
    fn place(&self) -> (usize, usize) {
        (self.i, self.bus().drives.len())
    }

    /// Run until the drive changes a line in `mask` it drives, a `call` returns, `limit`
    /// cycles pass, or before an instruction reaching the wires at or after `until_us`:
    /// `(reason, cycle)`.
    #[pyo3(signature = (mask, limit, until_us=None))]
    fn run_until(
        &mut self,
        mask: u32,
        limit: u64,
        until_us: Option<f64>,
    ) -> PyResult<(&'static str, u64)> {
        let until = until_us.map(tick_of).transpose()?;
        let (why, at) = self.bus().run_until_at(&[self.i], mask, limit, until);
        Ok((stop_name(why), at))
    }

    /// [`Drive::run_until`] with the lines then low on the bus: `(reason, cycle, low)`.
    #[pyo3(signature = (mask, limit, until_us=None))]
    fn run_until_low(
        &mut self,
        mask: u32,
        limit: u64,
        until_us: Option<f64>,
    ) -> PyResult<(&'static str, u64, u32)> {
        let (why, at) = self.run_until(mask, limit, until_us)?;
        Ok((why, at, self.bus_low()))
    }

    /// [`Drive::run_until_any`] with the lines then low on the bus at the leader's time.
    #[pyo3(signature = (mask, limit, until_us=None))]
    fn run_until_any_low(
        &mut self,
        mask: u32,
        limit: u64,
        until_us: Option<f64>,
    ) -> PyResult<(&'static str, u64, u32)> {
        let (why, at) = self.run_until_any(mask, limit, until_us)?;
        let s = self.bus();
        Ok((why, at, s.bus_low(s.seen(0))))
    }

    /// Run until the bus lines in `mask` read `low` held low as this drive sees the bus,
    /// rise included, the drive halts, `limit` cycles pass or before `until_us`:
    /// `(reason, cycle, bus low, the time read)`, every drive of the bus running.
    #[pyo3(signature = (mask, low, limit, until_us=None))]
    fn wait_low(
        &mut self,
        mask: u32,
        low: u32,
        limit: u64,
        until_us: Option<f64>,
    ) -> PyResult<(&'static str, u64, u32, f64)> {
        let until = until_us.map(tick_of).transpose()?;
        let mut bus = self.bus();
        let mut watch: Vec<usize> = (0..bus.drives.len()).collect();
        watch.swap(0, self.i);
        let (why, cycle, at, now) = bus.wait_low(&watch, mask, low, limit, until);
        Ok((stop_name(why), cycle, now, at as f64 / TICKS_US))
    }

    /// Run the host program `ops` (`(op, a, b, c, d)` each, `vagrant_moses.hostprog`)
    /// until `n` bytes are done, every drive of the bus running, this one leading:
    /// `(reason, state, host_low, cycle)`: the lines the host holds at the end, `follow`
    /// included, and this drive's cycle count. `resume` continues a state a limit stopped;
    /// `after` starts this program at another's time and lines; else `at_us` (None: now)
    /// is its origin, `"late"` if a drive already sampled at or past it.
    #[pyo3(signature = (ops, n, data, budget, limit, cut, follow, stamps, clock_hz, sync, resume=None, after=None, at_us=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_host(
        &mut self,
        ops: Vec<(u8, u32, u32, u32, u32)>,
        n: usize,
        data: Option<Vec<u8>>,
        budget: u64,
        limit: u64,
        cut: Option<(usize, u64)>,
        follow: Vec<(u32, u32)>,
        stamps: bool,
        clock_hz: u64,
        sync: u64,
        resume: Option<PyRef<'_, HostState>>,
        after: Option<PyRef<'_, HostState>>,
        at_us: Option<f64>,
    ) -> PyResult<(&'static str, HostState, u32, u64)> {
        let at = at_us.map(tick_of).transpose()?;
        if let Some(&(op, ..)) = ops.iter().find(|o| o.0 > hostprog::STOP) {
            return Err(PyValueError::new_err(format!("no op {op}")));
        }
        if clock_hz == 0 {
            return Err(PyValueError::new_err("a clock of 0 Hz"));
        }
        let ops: Vec<Op> = ops
            .into_iter()
            .map(|(op, a, b, c, d)| Op { op, a, b, c, d })
            .collect();
        let mut bus = self.bus();
        let mut watch: Vec<usize> = (0..bus.drives.len()).collect();
        watch.swap(0, self.i);
        let lines = (1 << moses_core::drive::IEC_LINES) - 1;
        let mut run = match (resume, after) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("resume or after, not both"));
            }
            (Some(r), None) => r.run.clone(),
            (None, Some(r)) => r.run.after(),
            (None, None) => {
                let now = bus.now();
                let origin = at.unwrap_or(now);
                let run = HostRun::new(origin, bus.host_low(origin) & lines);
                if at.is_some_and(|t| t < now && bus.sampled_since(t)) {
                    let cycle = bus.drives[self.i].cpu().cycles;
                    let low = bus.host_low(now) & lines;
                    return Ok(("late", HostState { run, clock_hz }, low, cycle));
                }
                run
            }
        };
        let opts = HostOpts {
            budget,
            limit,
            cut,
            follow,
            stamps,
            clock_hz,
            sync,
        };
        let why = hostprog::run(&mut bus, &watch, &ops, n, data.as_deref(), &opts, &mut run);
        let at = bus.now().max(run.tick(run.h, clock_hz));
        let low = bus.host_low(at) & lines;
        let cycle = bus.drives[self.i].cpu().cycles;
        Ok((host_stop(why), HostState { run, clock_hz }, low, cycle))
    }

    /// The time from which nothing already on the wires can change a line, in
    /// microseconds: no earlier than now.
    #[getter]
    fn settled_us(&self) -> f64 {
        self.bus().settled() as f64 / TICKS_US
    }

    /// [`Drive::run_until`] on any drive of the bus, `limit` and the cycle the leader's.
    #[pyo3(signature = (mask, limit, until_us=None))]
    fn run_until_any(
        &mut self,
        mask: u32,
        limit: u64,
        until_us: Option<f64>,
    ) -> PyResult<(&'static str, u64)> {
        let until = until_us.map(tick_of).transpose()?;
        let mut bus = self.bus();
        let all: Vec<usize> = (0..bus.drives.len()).collect();
        let (why, at) = bus.run_until_at(&all, mask, limit, until);
        Ok((stop_name(why), at))
    }

    /// The 6526/8520 serial port's start delay in cycles.
    #[getter]
    fn cia_delay(&self) -> u64 {
        self.inner().cia_delay()
    }
    #[setter]
    fn set_cia_delay(&mut self, v: u64) -> PyResult<()> {
        self.inner().set_cia_delay(v).map_err(PyValueError::new_err)
    }

    /// Put a RAM fault on the drive: `"stuck"` (addr, mask, value), `"coupling"`
    /// (aggressor, bit, victim) or `"alias"` (lo, hi, backing); `"mirror"` as an alias
    /// that clearing keeps.
    fn add_fault(&mut self, kind: &str, a: u32, b: u32, c: u32) -> PyResult<()> {
        let narrow = |v: u32, top: u32| {
            if v <= top {
                Ok(v)
            } else {
                Err(PyValueError::new_err(format!("{v:#x} is over {top:#x}")))
            }
        };
        let mut d = self.inner();
        let r = match kind {
            "stuck" => d.add_fault(Fault::Stuck {
                addr: narrow(a, 0xFFFF)? as u16,
                mask: narrow(b, 0xFF)? as u8,
                value: narrow(c, 0xFF)? as u8,
            }),
            "coupling" => d.add_fault(Fault::Coupling {
                aggressor: narrow(a, 0xFFFF)? as u16,
                bit: narrow(b, 0xFF)? as u8,
                victim: narrow(c, 0xFFFF)? as u16,
            }),
            "alias" | "mirror" => {
                let (lo, hi) = (narrow(a, 0xFFFF)? as u16, narrow(b, 0x10000)?);
                if kind == "alias" {
                    d.add_fault(Fault::Alias { lo, hi, backing: c })
                } else {
                    d.add_mirror(lo, hi, c)
                }
            }
            _ => return Err(PyValueError::new_err(format!("no fault {kind:?}"))),
        };
        r.map_err(PyValueError::new_err)
    }

    fn clear_faults(&mut self) {
        self.inner().clear_faults()
    }

    /// The faults added, `(kind, a, b, c)` as `add_fault` takes them.
    #[getter]
    fn faults(&self) -> Vec<(&'static str, u32, u32, u32)> {
        self.inner()
            .faults()
            .iter()
            .map(|f| match *f {
                Fault::Stuck { addr, mask, value } => {
                    ("stuck", addr as u32, mask as u32, value as u32)
                }
                Fault::Coupling {
                    aggressor,
                    bit,
                    victim,
                } => ("coupling", aggressor as u32, bit as u32, victim as u32),
                Fault::Alias { lo, hi, backing } => ("alias", lo as u32, hi, backing),
            })
            .collect()
    }

    /// The CPU's clock in Hz.
    #[getter]
    fn hz(&self) -> u64 {
        self.inner().hz()
    }

    /// Put an MFM disk (or none) in the 1581.
    fn insert(&mut self, disk: Option<MfmArg<'_>>, changed: bool) -> PyResult<()> {
        self.inner()
            .insert(disk.map(mfm_in), changed)
            .map_err(PyValueError::new_err)
    }

    /// Put a GCR disk in a 1541 or 1571.
    fn insert_gcr(&mut self, media: &Bound<'_, PyDict>) -> PyResult<()> {
        let disk = MediaArgs::from_dict(media)?.gcr();
        self.inner()
            .insert_disk(disk)
            .map_err(PyValueError::new_err)
    }

    /// Replace one track's cells (1541, 1571) or bytes and flags (1581) in place.
    fn set_track(&mut self, track: TrackArg<'_>) -> PyResult<()> {
        let mut d = self.inner();
        let r = if d.model() == DriveModel::D1581 {
            let (c, h, data, flags) = &track;
            d.set_mfm_track((*c, *h), data.as_bytes(), flags.as_bytes())
        } else {
            let (key, t) = gcr_track(&track);
            d.set_track(key, t)
        };
        r.map_err(PyValueError::new_err)
    }

    /// The 1571 track 0 sensor's edge halftrack.
    #[getter]
    fn sensor_edge(&self) -> i8 {
        self.inner().sensor_edge()
    }
    #[setter]
    fn set_sensor_edge(&mut self, v: i8) -> PyResult<()> {
        self.inner()
            .set_sensor_edge(v)
            .map_err(PyValueError::new_err)
    }

    /// A CPU read of `addr` now, with a register's side effects.
    fn cpu_read(&mut self, addr: u16) -> u8 {
        self.inner().cpu_read(addr)
    }

    /// The 1581's disk as it now is.
    fn mfm_disk<'py>(&self, py: Python<'py>) -> Option<MfmOut<'py>> {
        mfm_out(py, self.inner().mfm_disk())
    }

    fn wd_stats<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        wd_stats(PyDict::new(py), &mut self.inner())
    }

    /// Set a WD1772 counter or the write protect sensor.
    fn set_wd(&mut self, name: &str, value: i64) -> PyResult<()> {
        let mut d = self.inner();
        let w = &mut d.fdc_mut().w;
        match name {
            "write_protect" => w.wp = (value != 0) as i64,
            "cylinder" => w.cyl = value,
            "drq_slack" => w.slack = value,
            "drq_wait" => w.wait = value,
            _ => return Err(PyValueError::new_err(format!("{name:?} is not settable"))),
        }
        Ok(())
    }

    fn mech_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        mech_stats(PyDict::new(py), &self.inner())
    }

    /// The host holds exactly the lines in `low` low from `at_us` (None: now), one bit
    /// per line.
    #[pyo3(signature = (low, at_us=None))]
    fn set_host_low(&mut self, low: u32, at_us: Option<f64>) -> PyResult<()> {
        let lines = moses_core::drive::IEC_LINES;
        if low >> lines != 0 {
            return Err(PyValueError::new_err(format!(
                "no lines {:#x}",
                low >> lines << lines
            )));
        }
        let at = at_us.map(tick_of).transpose()?;
        let mut s = self.bus();
        let at = at.unwrap_or_else(|| s.tick(self.i));
        s.set_host_low(low, Some(at));
        Ok(())
    }

    /// The host pulls `line` low (`low`) or releases it at `at_us` (None: now).
    #[pyo3(signature = (line, low, at_us=None))]
    fn set_line(&mut self, line: u32, low: bool, at_us: Option<f64>) -> PyResult<()> {
        if line >= moses_core::drive::IEC_LINES {
            return Err(PyValueError::new_err(format!("no line {line}")));
        }
        let at = at_us.map(tick_of).transpose()?;
        let mut s = self.bus();
        let at = at.unwrap_or_else(|| s.tick(self.i));
        s.set_line(line, low, Some(at));
        Ok(())
    }

    /// Replace the host's changes after `after_us` (None: now) with `changes`, `(time in
    /// us, lines held low)`.
    #[pyo3(signature = (changes, after_us=None))]
    fn schedule_lines(&mut self, changes: Vec<(f64, u32)>, after_us: Option<f64>) -> PyResult<()> {
        let ticks = changes
            .iter()
            .map(|&(t, low)| Ok((tick_of(t)?, low)))
            .collect::<PyResult<Vec<_>>>()?;
        let after = after_us.map(tick_of).transpose()?;
        let mut s = self.bus();
        let after = after.unwrap_or_else(|| s.tick(self.i));
        s.schedule(Some(after), &ticks)
            .map_err(PyValueError::new_err)
    }

    /// The time the drive's next instruction starts, in microseconds from its cycle 0.
    #[getter]
    fn now_us(&self) -> f64 {
        self.bus().tick(self.i) as f64 / TICKS_US
    }

    /// The lines low on the bus now (or at `at_us`), one bit per line.
    #[pyo3(signature = (at_us=None))]
    fn bus_low_at(&self, at_us: Option<f64>) -> PyResult<u32> {
        let at = at_us.map(tick_of).transpose()?;
        let s = self.bus();
        Ok(s.bus_low(at.unwrap_or_else(|| s.seen(self.i))))
    }

    /// The lines low on the bus as the drive's current cycle sees them, one bit per line.
    #[getter]
    fn bus_low(&self) -> u32 {
        let s = self.bus();
        s.bus_low(s.seen(self.i))
    }

    /// The lines the host holds low.
    #[getter]
    fn host_low(&self) -> u32 {
        let s = self.bus();
        s.host_low(s.seen(self.i))
    }

    /// The lines the drive holds low.
    #[getter]
    fn drive_low(&self) -> u32 {
        self.inner().driven()
    }

    /// The bus's released CLK, DATA and SRQ read low this many more microseconds.
    #[getter]
    fn rise_us(&self) -> f64 {
        self.bus().rise_us()
    }
    #[setter]
    fn set_rise_us(&mut self, v: f64) {
        self.bus().set_rise(v.max(0.0));
    }

    /// The drive's port B bus read jitter (us) and its seed.
    #[getter]
    fn jitter(&self) -> (f64, u64) {
        self.bus().jitter(self.i)
    }

    fn set_jitter(&mut self, jitter_us: f64, seed: u64) -> PyResult<()> {
        let i = self.i;
        self.bus()
            .set_jitter(i, jitter_us, seed)
            .map_err(PyValueError::new_err)
    }

    /// Run `cycles` drive cycles, to the first instruction boundary past them; the other
    /// drives on the bus to the same time.
    fn run(&mut self, cycles: u64) {
        let i = self.i;
        self.bus().run_drive(i, cycles);
    }

    #[getter]
    fn cycles(&self) -> u64 {
        self.inner().cpu().cycles
    }

    #[getter]
    fn pc(&self) -> u16 {
        self.inner().cpu().pc
    }
    #[setter]
    fn set_pc(&mut self, v: u16) {
        self.inner().cpu_mut().pc = v;
    }
    #[getter]
    fn a(&self) -> u8 {
        self.inner().cpu().a
    }
    #[setter]
    fn set_a(&mut self, v: u8) {
        self.inner().cpu_mut().a = v;
    }
    #[getter]
    fn x(&self) -> u8 {
        self.inner().cpu().x
    }
    #[setter]
    fn set_x(&mut self, v: u8) {
        self.inner().cpu_mut().x = v;
    }
    #[getter]
    fn y(&self) -> u8 {
        self.inner().cpu().y
    }
    #[setter]
    fn set_y(&mut self, v: u8) {
        self.inner().cpu_mut().y = v;
    }
    #[getter]
    fn sp(&self) -> u8 {
        self.inner().cpu().sp
    }
    #[setter]
    fn set_sp(&mut self, v: u8) {
        self.inner().cpu_mut().sp = v;
    }
    #[getter]
    fn p(&self) -> u8 {
        self.inner().cpu().p()
    }
    #[setter]
    fn set_p(&mut self, v: u8) {
        self.inner().cpu_mut().set_p(v);
    }

    fn peek(&self, addr: u16) -> u8 {
        self.inner().peek(addr)
    }

    fn poke(&mut self, addr: u16, v: u8) {
        self.inner().poke(addr, v)
    }

    /// `n` bytes from `addr` as `peek` reads them.
    fn read<'py>(&self, py: Python<'py>, addr: u16, n: usize) -> Bound<'py, PyBytes> {
        let d = self.inner();
        let out: Vec<u8> = (0..n)
            .map(|i| d.peek(addr.wrapping_add(i as u16)))
            .collect();
        PyBytes::new(py, &out)
    }

    /// `data` from `addr` as `poke` writes it.
    fn write(&mut self, addr: u16, data: &[u8]) {
        let mut d = self.inner();
        for (i, &b) in data.iter().enumerate() {
            d.poke(addr.wrapping_add(i as u16), b);
        }
    }

    fn call(&mut self, addr: u16) {
        self.inner().call(addr)
    }

    #[getter]
    fn halted(&self) -> bool {
        self.inner().halted()
    }
    #[setter]
    fn set_halted(&mut self, v: bool) {
        self.inner().set_halted(v)
    }

    #[getter]
    fn halftrack(&self) -> u8 {
        self.inner().halftrack()
    }
    #[setter]
    fn set_halftrack(&mut self, v: u8) {
        self.inner().set_halftrack(v)
    }

    fn reset(&mut self) {
        self.inner().reset()
    }

    /// The whole bus's state: its settings, every drive, the host and the wires.
    fn save<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.bus().save())
    }

    fn load(&mut self, state: &[u8]) -> PyResult<()> {
        self.bus().load(state).map_err(PyRuntimeError::new_err)
    }

    fn set_trace(&mut self, on: bool) {
        let i = self.i;
        self.bus().set_trace(i, on)
    }

    /// The instruction, access and line records since last taken, as packed bytes.
    fn take_trace<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let i = self.i;
        let t = self.bus().take_trace(i);
        (
            PyBytes::new(py, &t.inst),
            PyBytes::new(py, &t.access),
            PyBytes::new(py, &t.lines),
            PyBytes::new(py, &t.mech),
        )
    }

    /// The tracks given or written, and the disk's rpm, seed and write protect.
    fn disk<'py>(&self, py: Python<'py>) -> DiskOut<'py> {
        disk_out(py, &self.inner())
    }
}

/// `drive`'s disk as Python takes it.
pub fn disk_out<'py>(py: Python<'py>, drive: &Inner) -> DiskOut<'py> {
    let d = drive.disk();
    let tracks = d
        .tracks
        .iter()
        .map(|((side, ht), t)| {
            (
                *side,
                *ht,
                PyBytes::new(py, &t.cells),
                PyBytes::new(py, &t.weak),
            )
        })
        .collect();
    (
        tracks,
        d.rpm,
        d.seed,
        d.write_protect,
        d.wander,
        d.index_fraction,
    )
}

/// The WD1772's constants by nybulah's `simwd` names.
fn wd1772_constants(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    for &(k, v) in wd1772::NAMED {
        out.set_item(k, v)?;
    }
    out.set_item("INDEX_FRACTION", wd1772::INDEX_FRACTION)?;
    out.set_item(
        "STEP_CYCLES",
        wd1772::STEP_CYCLES.map(|r| r.to_vec()).to_vec(),
    )?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Drive>()?;
    m.add_class::<HostState>()?;
    m.add(
        "RPM",
        (
            moses_core::drive::mech::RPM_MIN,
            moses_core::drive::mech::RPM_MAX,
        ),
    )?;
    m.add(
        "WANDER_PERIOD_MIN",
        moses_core::drive::mech::WANDER_PERIOD_MIN,
    )?;
    m.add("INDEX_FRACTION", moses_core::drive::mech::INDEX_FRACTION)?;
    m.add("CIA_DELAY_MAX", moses_core::drive::CIA_DELAY_MAX)?;
    m.add("WD1772", wd1772_constants(m.py())?)?;
    m.add(
        "SENSOR",
        (
            moses_core::drive::mech::SENSOR_EDGE,
            moses_core::drive::mech::SENSOR_STUCK_ON,
            moses_core::drive::mech::SENSOR_STUCK_OFF,
        ),
    )
}
