//! Synchronous instruction semantics supplied by a trusted native translation.

use jennings_core::{Bus, Cpu};
use libloading::Library;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    PyResult,
};
use std::{ffi::c_void, path::PathBuf};

#[repr(C)]
pub struct State {
    pc: u16,
    a: u8,
    x: u8,
    y: u8,
    sp: u8,
    p: u8,
}

type Access = unsafe extern "C" fn(*mut c_void, u8, u16, u8) -> u8;
pub type Step = unsafe extern "C" fn(*mut State, u8, *mut c_void, Access) -> u32;

pub fn open(path: PathBuf) -> PyResult<(Library, Step)> {
    if !path.is_absolute() {
        return Err(PyValueError::new_err(
            "translation requires an absolute path",
        ));
    }
    let error = |e: libloading::Error| PyValueError::new_err(e.to_string());
    // SAFETY: the caller supplies a trusted library implementing the documented ABI.
    unsafe {
        let lib = Library::new(path).map_err(error)?;
        let step = *lib.get::<Step>(b"moses_step_v1").map_err(error)?;
        Ok((lib, step))
    }
}

unsafe extern "C" fn access<B: Bus>(ctx: *mut c_void, kind: u8, addr: u16, value: u8) -> u8 {
    // SAFETY: ctx borrows the bus exclusively for the synchronous step.
    let bus = unsafe { &mut *ctx.cast::<B>() };
    match kind {
        0 => return bus.fetch(addr),
        1 => return bus.load(addr),
        2 => bus.store(addr, value),
        3 => return bus.stack_read(addr),
        4 => bus.stack_write(addr, value),
        5 => return bus.read(addr),
        _ => return 0,
    }
    value
}

pub fn execute<B: Bus>(step: Step, cpu: &mut Cpu, bus: &mut B) -> PyResult<()> {
    let mut state = State {
        pc: cpu.pc,
        a: cpu.a,
        x: cpu.x,
        y: cpu.y,
        sp: cpu.sp,
        p: cpu.p(),
    };
    let op = bus.fetch(cpu.pc);
    // SAFETY: the run holds the library and the ABI forbids retaining the borrowed pointers.
    let cycles = unsafe { step(&mut state, op, (bus as *mut B).cast(), access::<B>) };
    if cycles == 0 {
        return Err(PyRuntimeError::new_err(format!(
            "untranslated opcode ${op:02X} at ${:04X}",
            cpu.pc
        )));
    }
    cpu.i_was = cpu.i;
    cpu.op = op;
    cpu.pc = state.pc;
    cpu.sp = state.sp;
    cpu.take_regs(Some([state.a, state.x, state.y, state.p]));
    cpu.cycles += u64::from(cycles);
    cpu.steps += 1;
    Ok(())
}
