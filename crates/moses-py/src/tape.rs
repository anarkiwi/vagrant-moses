//! The datasette's glue: tapes as `vagrant_moses.tape` makes them, its keys.

use moses_core::tape::Button;
use moses_core::Core;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// `tape` (TAP bytes or pulses) as the machine's pulses, by `vagrant_moses.tape.as_pulses`.
pub(crate) fn pulses(tape: &Bound<'_, PyAny>, ntsc: bool) -> PyResult<Vec<u32>> {
    let packed: Vec<u8> = tape
        .py()
        .import("vagrant_moses.tape")?
        .getattr("as_pulses")?
        .call1((tape, ntsc))?
        .call_method0("tobytes")?
        .extract()?;
    Ok(packed
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

/// Hold `button` on the datasette; refused without a tape.
pub(crate) fn press(core: &mut Core, button: Button) -> PyResult<()> {
    if core.tape_button(button) {
        Ok(())
    } else {
        Err(PyRuntimeError::new_err("no tape is inserted"))
    }
}

/// The name of `button` as `Machine.tape_button` gives it.
pub(crate) fn name(button: Button) -> &'static str {
    match button {
        Button::Stop => "stop",
        Button::Play => "play",
        Button::Record => "record",
        Button::Rewind => "rewind",
        Button::Forward => "forward",
    }
}
