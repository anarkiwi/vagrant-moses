"""Native instruction translations execute on the machine's banked, scheduled bus."""

import subprocess

import pytest

from vagrant_moses.machine import Machine, NativeSid

SOURCE = """
#include <stdint.h>
typedef struct {
  uint16_t pc;
  uint8_t a,x,y,sp,p;
} State;
typedef uint8_t (*Access)(void *, uint8_t, uint16_t, uint8_t);
uint32_t moses_step_v1(State *s, uint8_t op, void *ctx, Access bus) {
  if (op == 0xa9) {
    s->a = bus(ctx, 0, s->pc+1, 0);
    s->p = (s->p & 0x7d) | (s->a & 128) | (!s->a << 1);
    s->pc += 2;
    return 2;
  }
  if (op == 0x8d || op == 0x4c) {
    uint16_t a = bus(ctx, 0, s->pc+1, 0);
    a |= bus(ctx, 0, s->pc+2, 0) << 8;
    if (op == 0x4c) {
      s->pc = a;
      return 3;
    }
    bus(ctx, 2, a, s->a);
    s->pc += 3;
    return 4;
  }
  return 0;
}
"""


def test_translation(tmp_path):
    lib = tmp_path / "test.so"
    subprocess.run(
        ["cc", "-std=c11", "-shared", "-fPIC", "-o", lib, "-x", "c", "-"],
        input=SOURCE.encode(),
        check=True,
    )
    m = Machine(sids={0xD400: NativeSid("6581", source=True)})
    m.ram[0x1000:0x1008] = bytes.fromhex("a980 8d18d4 4c0010")
    end = m.reset(0x1000) + 50000
    other = m.clone()
    m.run(end)
    other.run(end, translation=lib)
    assert other.canonical_state() == m.canonical_state()
    writes = m.sids[0xD400].drain_writes()
    assert writes and writes == other.sids[0xD400].drain_writes()
    with pytest.raises(ValueError, match="absolute path"):
        m.run(end, translation=lib.name)
    with pytest.raises(ValueError):
        m.run(end, translation=tmp_path / "missing.so")
    m.reset(0x1000)
    m.ram[0x1000] = 0xEA
    with pytest.raises(RuntimeError, match="untranslated opcode"):
        m.run(m.cycle + 10, translation=lib)
