//! `vagrant_moses._core.Drive`: a 1541, 1571 or 1581 on its own wires with the host end of
//! the bus (`moses_core::drive::standalone`), for `vagrant_moses.drive`.

use std::collections::HashMap;

use moses_core::drive::standalone::Standalone;
use moses_core::drive::wd1772::{self, MfmDisk};
use moses_core::drive::{Disk, Drive as Inner, DriveModel, Stop, Track, WdConfig};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// `(side, halftrack, cells, weak)` as Python passes a track.
pub type TrackArg<'py> = (u8, u8, Bound<'py, PyBytes>, Bound<'py, PyBytes>);
/// The tracks, rpm, seed and write protect of a disk as returned to Python.
pub type DiskOut<'py> = (
    Vec<(u8, u8, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    f64,
    u64,
    bool,
    (f64, f64),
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

#[pyclass(module = "vagrant_moses._core", name = "Drive", unsendable)]
pub struct Drive {
    s: Standalone,
}

impl Drive {
    fn inner(&mut self) -> &mut Inner {
        &mut self.s.drive
    }
}

/// The media and tunables a drive is built with beyond its model, ROM and unit.
#[derive(Default)]
pub struct MediaArgs<'py> {
    pub tracks: Option<Vec<TrackArg<'py>>>,
    pub rpm: Option<f64>,
    pub seed: Option<u64>,
    pub write_protect: Option<bool>,
    pub wander: Option<(f64, f64)>,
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
            mfm: item(d, "mfm")?,
            wd: item(d, "wd")?,
        })
    }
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
    let disk = m.tracks.map(|ts| Disk {
        tracks: ts.iter().map(gcr_track).collect(),
        rpm: m.rpm.unwrap_or(300.0),
        wander: m.wander.unwrap_or((0.0, 1.0)),
        seed: m.seed.unwrap_or(0),
        write_protect: m.write_protect.unwrap_or(false),
    });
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

/// The 1581 WD1772's registers and counters by name, its events run to the drive's cycle.
pub fn wd_stats<'py>(py: Python<'py>, d: &mut Inner) -> PyResult<Bound<'py, PyDict>> {
    let w = &d.fdc_mut().w;
    let out = PyDict::new(py);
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
pub fn mech_stats<'py>(py: Python<'py>, d: &Inner) -> PyResult<Bound<'py, PyDict>> {
    let m = d.mech();
    let out = PyDict::new(py);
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
    }
}

#[pymethods]
impl Drive {
    #[new]
    #[pyo3(signature = (model, rom, unit=8, media=None, expansion=Vec::new(), trace=false))]
    fn new(
        model: &str,
        rom: &[u8],
        unit: u8,
        media: Option<&Bound<'_, PyDict>>,
        expansion: Vec<(u16, u16)>,
        trace: bool,
    ) -> PyResult<Self> {
        let d = match media {
            Some(m) => build(model, rom, unit, m, &expansion)?,
            None => Inner::with_expansion(model_of(model)?, rom, unit, None, &expansion)
                .map_err(PyValueError::new_err)?,
        };
        let mut s = Standalone::new(d);
        s.set_trace(trace);
        Ok(Drive { s })
    }

    /// Run until the drive changes a line in `mask` it drives, a `call` returns or `limit`
    /// cycles pass: `(reason, cycle)`.
    fn run_until(&mut self, mask: u32, limit: u64) -> (&'static str, u64) {
        let (why, at) = self.s.run_until(mask, limit);
        (stop_name(why), at)
    }

    /// The CPU's clock in Hz.
    #[getter]
    fn hz(&self) -> u64 {
        self.s.drive.hz()
    }

    /// Put an MFM disk (or none) in the 1581.
    fn insert(&mut self, disk: Option<MfmArg<'_>>, changed: bool) -> PyResult<()> {
        self.inner()
            .insert(disk.map(mfm_in), changed)
            .map_err(PyValueError::new_err)
    }

    /// The 1581's disk as it now is.
    fn mfm_disk<'py>(&self, py: Python<'py>) -> Option<MfmOut<'py>> {
        mfm_out(py, self.s.drive.mfm_disk())
    }

    fn wd_stats<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        wd_stats(py, self.inner())
    }

    /// Set a WD1772 counter or the write protect sensor.
    fn set_wd(&mut self, name: &str, value: i64) -> PyResult<()> {
        let w = &mut self.inner().fdc_mut().w;
        match name {
            "write_protect" => w.wp = (value != 0) as i64,
            "drq_slack" => w.slack = value,
            "drq_wait" => w.wait = value,
            _ => return Err(PyValueError::new_err(format!("{name:?} is not settable"))),
        }
        Ok(())
    }

    fn mech_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        mech_stats(py, &self.s.drive)
    }

    /// The host pulls `line` low (`low`) or releases it, now.
    fn set_line(&mut self, line: u32, low: bool) {
        self.s.set_line(line, low)
    }

    /// The lines low on the bus, one bit per line.
    #[getter]
    fn bus_low(&self) -> u32 {
        self.s.bus_low()
    }

    /// The lines the host holds low.
    #[getter]
    fn host_low(&self) -> u32 {
        self.s.host_low()
    }

    /// The lines the drive holds low.
    #[getter]
    fn drive_low(&self) -> u32 {
        self.s.drive.driven()
    }

    /// Run `cycles` drive cycles, to the first instruction boundary past them.
    fn run(&mut self, cycles: u64) {
        self.s.run(cycles);
    }

    #[getter]
    fn cycles(&self) -> u64 {
        self.s.drive.cpu().cycles
    }

    #[getter]
    fn pc(&self) -> u16 {
        self.s.drive.cpu().pc
    }
    #[setter]
    fn set_pc(&mut self, v: u16) {
        self.inner().cpu_mut().pc = v;
    }
    #[getter]
    fn a(&self) -> u8 {
        self.s.drive.cpu().a
    }
    #[setter]
    fn set_a(&mut self, v: u8) {
        self.inner().cpu_mut().a = v;
    }
    #[getter]
    fn x(&self) -> u8 {
        self.s.drive.cpu().x
    }
    #[setter]
    fn set_x(&mut self, v: u8) {
        self.inner().cpu_mut().x = v;
    }
    #[getter]
    fn y(&self) -> u8 {
        self.s.drive.cpu().y
    }
    #[setter]
    fn set_y(&mut self, v: u8) {
        self.inner().cpu_mut().y = v;
    }
    #[getter]
    fn sp(&self) -> u8 {
        self.s.drive.cpu().sp
    }
    #[setter]
    fn set_sp(&mut self, v: u8) {
        self.inner().cpu_mut().sp = v;
    }
    #[getter]
    fn p(&self) -> u8 {
        self.s.drive.cpu().p()
    }
    #[setter]
    fn set_p(&mut self, v: u8) {
        self.inner().cpu_mut().set_p(v);
    }

    fn peek(&self, addr: u16) -> u8 {
        self.s.drive.peek(addr)
    }

    fn poke(&mut self, addr: u16, v: u8) {
        self.inner().poke(addr, v)
    }

    /// `n` bytes from `addr` as `peek` reads them.
    fn read<'py>(&self, py: Python<'py>, addr: u16, n: usize) -> Bound<'py, PyBytes> {
        let out: Vec<u8> = (0..n)
            .map(|i| self.s.drive.peek(addr.wrapping_add(i as u16)))
            .collect();
        PyBytes::new(py, &out)
    }

    /// `data` from `addr` as `poke` writes it.
    fn write(&mut self, addr: u16, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.inner().poke(addr.wrapping_add(i as u16), b);
        }
    }

    fn call(&mut self, addr: u16) {
        self.inner().call(addr)
    }

    #[getter]
    fn halted(&self) -> bool {
        self.s.drive.halted()
    }
    #[setter]
    fn set_halted(&mut self, v: bool) {
        self.inner().set_halted(v)
    }

    #[getter]
    fn halftrack(&self) -> u8 {
        self.s.drive.halftrack()
    }
    #[setter]
    fn set_halftrack(&mut self, v: u8) {
        self.inner().set_halftrack(v)
    }

    fn reset(&mut self) {
        self.inner().reset()
    }

    fn save<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.s.save())
    }

    fn load(&mut self, state: &[u8]) -> PyResult<()> {
        self.s.load(state).map_err(PyRuntimeError::new_err)
    }

    fn set_trace(&mut self, on: bool) {
        self.s.set_trace(on)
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
        let t = self.s.take_trace();
        (
            PyBytes::new(py, &t.inst),
            PyBytes::new(py, &t.access),
            PyBytes::new(py, &t.lines),
            PyBytes::new(py, &t.mech),
        )
    }

    /// The tracks given or written, and the disk's rpm, seed and write protect.
    fn disk<'py>(&self, py: Python<'py>) -> DiskOut<'py> {
        disk_out(py, &self.s.drive)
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
    (tracks, d.rpm, d.seed, d.write_protect, d.wander)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Drive>()
}
