//! `vagrant_moses._core.Drive`: a 1541 or 1571 on its own wires with the host end of the
//! bus (`moses_core::drive::standalone`), for `vagrant_moses.drive`.

use moses_core::drive::standalone::Standalone;
use moses_core::drive::{Disk, Drive as Inner, DriveModel, Track};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// `(side, halftrack, cells, weak)` as Python passes a track.
pub type TrackArg<'py> = (u8, u8, Bound<'py, PyBytes>, Bound<'py, PyBytes>);
/// The tracks, rpm, seed and write protect of a disk as returned to Python.
pub type DiskOut<'py> = (
    Vec<(u8, u8, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    f64,
    u64,
    bool,
);

pub fn model_of(name: &str) -> PyResult<DriveModel> {
    match name {
        "1541" => Ok(DriveModel::D1541),
        "1571" => Ok(DriveModel::D1571),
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

#[pymethods]
impl Drive {
    #[new]
    #[pyo3(signature = (model, rom, unit=8, tracks=None, rpm=300.0, seed=0, write_protect=false, expansion=Vec::new(), trace=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &str,
        rom: &[u8],
        unit: u8,
        tracks: Option<Vec<TrackArg<'_>>>,
        rpm: f64,
        seed: u64,
        write_protect: bool,
        expansion: Vec<(u16, u16)>,
        trace: bool,
    ) -> PyResult<Self> {
        let disk = disk_in(tracks, rpm, seed, write_protect);
        let d = Inner::with_expansion(model_of(model)?, rom, unit, disk, &expansion)
            .map_err(PyValueError::new_err)?;
        let mut s = Standalone::new(d);
        s.set_trace(trace);
        Ok(Drive { s })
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
    ) {
        let t = self.s.take_trace();
        (
            PyBytes::new(py, &t.inst),
            PyBytes::new(py, &t.access),
            PyBytes::new(py, &t.lines),
        )
    }

    /// The tracks given or written, and the disk's rpm, seed and write protect.
    fn disk<'py>(&self, py: Python<'py>) -> DiskOut<'py> {
        disk_out(py, &self.s.drive)
    }
}

/// The disk Python passes, if any.
pub fn disk_in(
    tracks: Option<Vec<TrackArg<'_>>>,
    rpm: f64,
    seed: u64,
    write_protect: bool,
) -> Option<Disk> {
    tracks.map(|ts| Disk {
        tracks: ts
            .iter()
            .map(|(side, ht, cells, weak)| {
                let track = Track {
                    cells: cells.as_bytes().to_vec(),
                    weak: weak.as_bytes().to_vec(),
                };
                ((*side, *ht), track)
            })
            .collect(),
        rpm,
        seed,
        write_protect,
    })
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
    (tracks, d.rpm, d.seed, d.write_protect)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Drive>()
}
