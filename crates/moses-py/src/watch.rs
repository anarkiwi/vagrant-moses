//! The folds of a free run's rings and copy log for `vagrant_moses._run_watch` and
//! `vagrant_moses.copies`.

use moses_core::watch::{Chips, Groups, Layout, Watch, ACCESSES, FETCHES};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

/// The bytes of the structured array `rows`, whose type must be `layout`.
fn packed(rows: &Bound<'_, PyAny>, layout: &Layout) -> PyResult<PyBuffer<u8>> {
    let dtype = rows.getattr("dtype")?;
    let mut same = dtype.getattr("itemsize")?.extract::<usize>()? == layout.size;
    let fields = dtype.getattr("fields")?;
    for &(name, kind, offset) in layout.fields {
        same = same && !fields.is_none() && fields.contains(name)?;
        if same {
            let field = fields.get_item(name)?;
            same = field.get_item(0)?.getattr("str")?.extract::<String>()? == kind
                && field.get_item(1)?.extract::<usize>()? == offset;
        }
    }
    if !same {
        return Err(PyValueError::new_err(format!(
            "a ring's records are {dtype}, not {} bytes of {:?}",
            layout.size, layout.fields
        )));
    }
    PyBuffer::get(&rows.call_method1("view", ("u1",))?)
}

/// The records of `N` bytes in `buf`.
fn records<'a, const N: usize>(_py: Python<'a>, buf: &'a PyBuffer<u8>) -> PyResult<&'a [[u8; N]]> {
    let bytes = buf
        .as_slice_ptr()
        .ok_or_else(|| PyValueError::new_err("a ring's records are not contiguous"))?;
    // SAFETY: `buf` keeps the array's memory alive for `'a`, and nothing writes it while this
    // thread is attached to the interpreter, as `_py` shows it is.
    Ok(unsafe { bytes.as_ref() }.as_chunks().0)
}

fn le(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|k| k.to_le_bytes()).collect()
}

/// ``Watch(table, devices, cart, sid, sentinel, frame)``: `moses_core::watch::Watch` by the
/// opcode ``table`` (``vagrant_moses.smc.trace_table()``), the access ring's chip numbers of the
/// I/O ``devices``, the ``cart`` windows and the ``sid``, and the cycles of a video ``frame``.
#[pyclass(module = "vagrant_moses._core", name = "Watch")]
pub struct PyWatch(Watch);

#[pymethods]
impl PyWatch {
    #[new]
    fn new(
        table: &[u8],
        devices: Vec<u8>,
        cart: Vec<u8>,
        sid: u8,
        sentinel: u16,
        frame: i64,
    ) -> PyResult<Self> {
        let flags: Vec<u16> = table
            .as_chunks()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        let table = flags
            .try_into()
            .map_err(|_| PyValueError::new_err("a table has one entry per opcode"))?;
        if frame < 1 {
            return Err(PyValueError::new_err("a frame has no cycles"));
        }
        let chips = Chips { devices, cart, sid };
        Ok(PyWatch(Watch::new(table, chips, sentinel, frame)))
    }

    /// Fold the instruction ring's ``rows`` and the access ring's ``bus``
    /// (`moses_core::watch::Watch::take`).
    fn take(
        &mut self,
        rows: &Bound<'_, PyAny>,
        bus: &Bound<'_, PyAny>,
        marks: Vec<(i64, bool)>,
        origin: i64,
        last: bool,
    ) -> PyResult<()> {
        let py = rows.py();
        let (rows, bus) = (packed(rows, &FETCHES)?, packed(bus, &ACCESSES)?);
        let (rows, bus) = (records(py, &rows)?, records(py, &bus)?);
        self.0.take(rows, bus, &marks, origin, last);
        Ok(())
    }

    /// The distinct rows by name as ascending little-endian uint64 bytes
    /// (`moses_core::watch::Watch::rows`).
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, keys) in self.0.rows() {
            out.set_item(name, PyBytes::new(py, &le(&keys)))?;
        }
        Ok(out)
    }

    /// Little-endian int64 ``(cycle, pc, mapping)`` rows: the first instruction after each
    /// interrupt vector read.
    fn entered<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let rows = self.0.entered().iter().flatten();
        let bytes: Vec<u8> = rows.flat_map(|v| v.to_le_bytes()).collect();
        PyBytes::new(py, &bytes)
    }

    /// The last value written to each SID register.
    fn sid<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.sid())
    }
}

/// The fields of a ``vagrant_moses.machine.Copy`` read, by position.
const COPY: [(usize, &str); 8] = [
    (0, "cycle"),
    (1, "pc"),
    (2, "dst"),
    (3, "src"),
    (4, "chip"),
    (5, "src_chip"),
    (6, "under_io"),
    (7, "src_mapping"),
];

/// A copy from memory to RAM: its store's pc, its ``dst << 17 | src << 1 | under_io`` and, for
/// a load from a cartridge window, the mapping it was loaded under.
struct Copied {
    pc: u16,
    pair: u64,
    cart: Option<u16>,
}

/// ``Copies(fields, memory, cart, loaders, kernal)``: the distinct pairs of the copies to RAM
/// from the chips named in ``memory``, by store and by cartridge load, but the ``loaders``'
/// ``(pc, src)`` under a mapping with the bit ``kernal``. ``fields`` are the names of a copy's.
#[pyclass(module = "vagrant_moses._core", name = "Copies")]
pub struct PyCopies {
    memory: Vec<String>,
    cart: Vec<String>,
    loaders: Vec<(u16, u16)>,
    kernal: u16,
    waiting: Vec<Copied>,
    sites: Groups,
    carts: Groups,
}

#[pymethods]
impl PyCopies {
    #[new]
    fn new(
        fields: Vec<String>,
        memory: Vec<String>,
        cart: Vec<String>,
        loaders: Vec<(u16, u16)>,
        kernal: u16,
    ) -> PyResult<Self> {
        if COPY
            .iter()
            .any(|&(i, name)| fields.get(i).is_none_or(|f| f != name))
        {
            return Err(PyValueError::new_err(format!(
                "a copy's fields are {fields:?}, not {COPY:?}"
            )));
        }
        Ok(PyCopies {
            memory,
            cart,
            loaders,
            kernal,
            waiting: Vec::new(),
            sites: Groups::default(),
            carts: Groups::default(),
        })
    }

    /// Read the copies ``log`` and give the little-endian int64 cycles of those from memory to
    /// RAM, for `keep` to be told their mappings.
    fn read<'py>(&mut self, log: &Bound<'py, PyList>) -> PyResult<Bound<'py, PyBytes>> {
        self.waiting.clear();
        let mut cycles = Vec::new();
        for row in log.iter() {
            let row = row.cast::<PyTuple>()?;
            if row.get_item(4)?.extract::<&str>()? != "ram" {
                continue;
            }
            let chip = row.get_item(5)?;
            let chip = chip.extract::<&str>()?;
            if !self.memory.iter().any(|m| m == chip) {
                continue;
            }
            let word = |i| row.get_item(i).and_then(|v| v.extract::<u16>());
            let under = row.get_item(6)?.extract::<bool>()?;
            cycles.extend(row.get_item(0)?.extract::<i64>()?.to_le_bytes());
            self.waiting.push(Copied {
                pc: word(1)?,
                pair: (word(2)? as u64) << 17 | (word(3)? as u64) << 1 | under as u64,
                cart: match self.cart.iter().any(|c| c == chip) {
                    true => Some(word(7)?),
                    false => None,
                },
            });
        }
        Ok(PyBytes::new(log.py(), &cycles))
    }

    /// Keep the copies last read, each under its mapping in ``mappings``, but those with -1.
    fn keep(&mut self, py: Python<'_>, mappings: PyBuffer<i64>) -> PyResult<()> {
        let mappings = mappings.to_vec(py)?;
        if mappings.len() != self.waiting.len() {
            return Err(PyValueError::new_err("one mapping per copy read"));
        }
        for (c, mapping) in self.waiting.drain(..).zip(mappings) {
            let Ok(mapping) = u16::try_from(mapping) else {
                continue;
            };
            let src = (c.pair >> 1) as u16;
            if mapping & self.kernal != 0 && self.loaders.contains(&(c.pc, src)) {
                continue;
            }
            let pc = (c.pc as u32) << 16;
            self.sites.add(pc | mapping as u32, c.pair);
            if let Some(cart) = c.cart {
                self.carts.add(pc | cart as u32, c.pair);
            }
        }
        Ok(())
    }

    /// ``(sites, carts)``: per ``(pc, mapping)``, in order of first sight, the ascending
    /// little-endian int64 pairs its stores copied, and those loaded from a cartridge window by
    /// the mapping they were loaded under.
    #[allow(clippy::type_complexity)]
    fn pairs<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Vec<((u16, u16), Bound<'py, PyBytes>)>,
        Vec<((u16, u16), Bound<'py, PyBytes>)>,
    ) {
        let of = |groups: &Groups| {
            let one = |(g, keys): (u32, Vec<u64>)| {
                (((g >> 16) as u16, g as u16), PyBytes::new(py, &le(&keys)))
            };
            groups.iter().map(one).collect()
        };
        (of(&self.sites), of(&self.carts))
    }
}
