// A C ABI over one libresidfp SID for the native machine: model, writes, reads,
// read-only clocking (clockSilent), a save/restore copy and the read-relevant
// state.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "EnvelopeGenerator.h"
#include "SID.h"
#include "State.h"
#include "WaveformGenerator.h"

namespace reSIDfp {

class Probe {
public:
  template <class T> static void put(std::vector<uint8_t> &out, T v) {
    uint8_t b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T));
    out.insert(out.end(), b, b + sizeof(T));
  }

  static void wave(std::vector<uint8_t> &out, const WaveformGenerator &w) {
    for (uint32_t v :
         {w.pw, w.shift_register, w.shift_latch, w.ring_msb_mask, w.no_noise,
          w.noise_output, w.no_noise_or_noise_output, w.no_pulse,
          w.pulse_output, w.waveform_output, w.accumulator, w.freq,
          w.tri_saw_pipeline, w.osc3, static_cast<uint32_t>(w.shift_pipeline),
          static_cast<uint32_t>(w.shift_register_reset),
          static_cast<uint32_t>(w.floating_output_ttl)})
      put(out, v);
    for (uint8_t v :
         {w.waveform, static_cast<uint8_t>(w.test),
          static_cast<uint8_t>(w.sync), static_cast<uint8_t>(w.test_or_reset),
          static_cast<uint8_t>(w.msb_rising)})
      put(out, v);
  }

  static void envelope(std::vector<uint8_t> &out, const EnvelopeGenerator &e) {
    put(out, e.lfsr);
    put(out, e.rate);
    for (uint32_t v : {e.exponential_counter, e.exponential_counter_period,
                       e.new_exponential_counter_period, e.state_pipeline,
                       e.envelope_pipeline, e.exponential_pipeline})
      put(out, v);
    for (uint8_t v :
         {static_cast<uint8_t>(e.state), static_cast<uint8_t>(e.next_state),
          static_cast<uint8_t>(e.counter_enabled), static_cast<uint8_t>(e.gate),
          static_cast<uint8_t>(e.resetLfsr), e.envelope_counter, e.attack,
          e.decay, e.sustain, e.release, e.env3})
      put(out, v);
  }

  static std::vector<uint8_t> canon(SID &s) {
    std::vector<uint8_t> out;
    put(out, static_cast<uint8_t>(s.model));
    put(out, static_cast<uint32_t>(s.nextVoiceSync));
    put(out, s.paddleX);
    put(out, s.paddleY);
    for (int v = 0; v < 3; ++v)
      wave(out, *s.voice[v].wave());
    envelope(out, *s.voice[2].envelope());
    return out;
  }
};

} // namespace reSIDfp

namespace {

constexpr double kClockHz = 985248.0;
constexpr double kSamplingHz = 8000.0;

reSIDfp::SID *make(int is8580) {
  auto *s = new (std::nothrow) reSIDfp::SID;
  if (s == nullptr)
    return nullptr;
  try {
    s->setChipModel(is8580 ? reSIDfp::CSG8580 : reSIDfp::MOS6581);
    s->setSamplingParameters(kClockHz, reSIDfp::DECIMATE, kSamplingHz);
  } catch (...) {
    delete s;
    return nullptr;
  }
  return s;
}

} // namespace

extern "C" {

void *moses_sid_new(int is8580) { return make(is8580); }

void *moses_sid_clone(void *p) {
  auto *s = static_cast<reSIDfp::SID *>(p);
  auto *c = make(s->getChipModel() == reSIDfp::CSG8580);
  if (c == nullptr)
    return nullptr;
  try {
    std::vector<char> buf(reSIDfp::State::size(*s));
    reSIDfp::State::saveState(*s, buf.data(), static_cast<int>(buf.size()));
    reSIDfp::State::restoreState(*c, buf.data(), static_cast<int>(buf.size()));
  } catch (...) {
    delete c;
    return nullptr;
  }
  return c;
}

void moses_sid_free(void *p) { delete static_cast<reSIDfp::SID *>(p); }

void moses_sid_write(void *p, int reg, uint8_t value) {
  static_cast<reSIDfp::SID *>(p)->write(reg & 0x1f, value);
}

uint8_t moses_sid_read(void *p, int reg) {
  return static_cast<reSIDfp::SID *>(p)->read(reg & 0x1f);
}

uint8_t moses_sid_peek(void *p, int reg) {
  return static_cast<const reSIDfp::SID *>(p)->peek(reg & 0x1f);
}

void moses_sid_clock(void *p, uint32_t cycles) {
  static_cast<reSIDfp::SID *>(p)->clockSilent(cycles);
}

size_t moses_sid_state_len(void *p) {
  return reSIDfp::State::size(*static_cast<reSIDfp::SID *>(p));
}

void moses_sid_save(void *p, uint8_t *out) {
  auto *s = static_cast<reSIDfp::SID *>(p);
  reSIDfp::State::saveState(*s, reinterpret_cast<char *>(out),
                            reSIDfp::State::size(*s));
}

void moses_sid_load(void *p, const uint8_t *in) {
  auto *s = static_cast<reSIDfp::SID *>(p);
  const int n = reSIDfp::State::size(*s);
  std::vector<char> buf(in, in + n);
  reSIDfp::State::restoreState(*s, buf.data(), n);
}

size_t moses_sid_canon(void *p, uint8_t *out, size_t cap) {
  const auto bytes = reSIDfp::Probe::canon(*static_cast<reSIDfp::SID *>(p));
  if (bytes.size() <= cap)
    std::memcpy(out, bytes.data(), bytes.size());
  return bytes.size();
}

} // extern "C"
