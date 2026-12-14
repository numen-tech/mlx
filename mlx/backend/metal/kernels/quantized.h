// Copyright © 2023-2024 Apple Inc.

#include <metal_simdgroup>
#include <metal_stdlib>

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];

using namespace metal;

#define MLX_MTL_CONST static constant constexpr const

MLX_MTL_CONST int SIMD_SIZE = 32;
MLX_MTL_CONST int QUAD_SIZE = 4;

template <int bits, int wsize = 8>
inline constexpr short get_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

template <int bits, int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector(const device T* x, thread U* x_thread) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  U sum = 0;

  if (bits == 1) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1];
      x_thread[i + 2] = x[i + 2];
      x_thread[i + 3] = x[i + 3];
      x_thread[i + 4] = x[i + 4];
      x_thread[i + 5] = x[i + 5];
      x_thread[i + 6] = x[i + 6];
      x_thread[i + 7] = x[i + 7];
    }
  }

  else if (bits == 2) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (bits == 4) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  return sum;
}

template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector_safe(const device T* x, thread U* x_thread, int N) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  U sum = 0;

  if (bits == 1) {
    for (int i = 0; i < N; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1];
      x_thread[i + 2] = x[i + 2];
      x_thread[i + 3] = x[i + 3];
      x_thread[i + 4] = x[i + 4];
      x_thread[i + 5] = x[i + 5];
      x_thread[i + 6] = x[i + 6];
      x_thread[i + 7] = x[i + 7];
    }
  }

  else if (bits == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);

      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (bits == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  for (int i = N; i < values_per_thread; i++) {
    x_thread[i] = 0;
  }

  return sum;
}

template <typename U, int values_per_thread, int bits>
inline U qdot(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  U accum = 0;

  if (bits == 1) {
    // One 32-bit load per 32 weights, bit-exact with the byte path. Needs
    // values_per_thread % 32 == 0 and a 4-byte aligned w.
    const device uint32_t* w32 = (const device uint32_t*)w;
    for (int i = 0; i < (values_per_thread / 32); i++) {
      uint32_t wb = w32[i];
      const thread U* xt = x_thread + 32 * i;
      for (int b = 0; b < 32; b++) {
        accum += select(U(0), xt[b], bool((wb >> b) & 1u));
      }
    }
  }

  else if (bits == 2) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

template <typename U, int values_per_thread, int bits>
inline U qdot_safe(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum,
    int N) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  U accum = 0;

  if (bits == 1) {
    for (int i = 0; i < (N / 8); i++) {
      uint8_t wb = w[i];
      accum += select(U(0), x_thread[8 * i], bool(wb & 0x01));
      accum += select(U(0), x_thread[8 * i + 1], bool(wb & 0x02));
      accum += select(U(0), x_thread[8 * i + 2], bool(wb & 0x04));
      accum += select(U(0), x_thread[8 * i + 3], bool(wb & 0x08));
      accum += select(U(0), x_thread[8 * i + 4], bool(wb & 0x10));
      accum += select(U(0), x_thread[8 * i + 5], bool(wb & 0x20));
      accum += select(U(0), x_thread[8 * i + 6], bool(wb & 0x40));
      accum += select(U(0), x_thread[8 * i + 7], bool(wb & 0x80));
    }
  }

  else if (bits == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (N / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

template <typename U, int values_per_thread, int bits>
inline void
qouter(const thread uint8_t* w, U x, U scale, U bias, thread U* result) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  if (bits == 1) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      uint8_t wb = w[i];
      result[8 * i] += x * (select(U(0), scale, bool(wb & 0x01)) + bias);
      result[8 * i + 1] += x * (select(U(0), scale, bool(wb & 0x02)) + bias);
      result[8 * i + 2] += x * (select(U(0), scale, bool(wb & 0x04)) + bias);
      result[8 * i + 3] += x * (select(U(0), scale, bool(wb & 0x08)) + bias);
      result[8 * i + 4] += x * (select(U(0), scale, bool(wb & 0x10)) + bias);
      result[8 * i + 5] += x * (select(U(0), scale, bool(wb & 0x20)) + bias);
      result[8 * i + 6] += x * (select(U(0), scale, bool(wb & 0x40)) + bias);
      result[8 * i + 7] += x * (select(U(0), scale, bool(wb & 0x80)) + bias);
    }
  }

  else if (bits == 2) {
    U s[4] = {scale, scale / 4.0f, scale / 16.0f, scale / 64.0f};
    for (int i = 0; i < (values_per_thread / 4); i++) {
      result[4 * i] += x * (s[0] * (w[i] & 0x03) + bias);
      result[4 * i + 1] += x * (s[1] * (w[i] & 0x0c) + bias);
      result[4 * i + 2] += x * (s[2] * (w[i] & 0x30) + bias);
      result[4 * i + 3] += x * (s[3] * (w[i] & 0xc0) + bias);
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      uint8_t w0 = w[3 * i];
      uint8_t w1 = w[3 * i + 1];
      uint8_t w2 = w[3 * i + 2];

      result[8 * i] += x * ((w0 & 0x7) * scale + bias);
      result[8 * i + 1] += x * (((w0 & 0x38) >> 3) * scale + bias);
      result[8 * i + 2] +=
          x * ((((w0 & 0xc0) >> 6) + ((w1 & 0x1) << 2)) * scale + bias);
      result[8 * i + 3] += x * (((w1 & 0xe) >> 1) * scale + bias);
      result[8 * i + 4] += x * (((w1 & 0x70) >> 4) * scale + bias);
      result[8 * i + 5] +=
          x * ((((w1 & 0x80) >> 7) + ((w2 & 0x3) << 1)) * scale + bias);
      result[8 * i + 6] += x * (((w2 & 0x1c) >> 2) * scale + bias);
      result[8 * i + 7] += x * (((w2 & 0xe0) >> 5) * scale + bias);
    }
  }

  else if (bits == 4) {
    U s[2] = {scale, scale / 16.0f};
    for (int i = 0; i < (values_per_thread / 2); i++) {
      result[2 * i] += x * (s[0] * (w[i] & 0x0f) + bias);
      result[2 * i + 1] += x * (s[1] * (w[i] & 0xf0) + bias);
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      uint8_t w0 = w[5 * i];
      uint8_t w1 = w[5 * i + 1];
      uint8_t w2 = w[5 * i + 2];
      uint8_t w3 = w[5 * i + 3];
      uint8_t w4 = w[5 * i + 4];
      result[8 * i] += x * ((w0 & 0x1f) * scale + bias);
      result[8 * i + 1] +=
          x * ((((w0 & 0xe0) >> 5) + ((w1 & 0x3) << 3)) * scale + bias);
      result[8 * i + 2] += x * (((w1 & 0x7c) >> 2) * scale + bias);
      result[8 * i + 3] +=
          x * ((((w1 & 0x80) >> 7) + ((w2 & 0xf) << 1)) * scale + bias);
      result[8 * i + 4] +=
          x * ((((w2 & 0xf0) >> 4) + ((w3 & 0x1) << 4)) * scale + bias);
      result[8 * i + 5] += x * (((w3 & 0x3e) >> 1) * scale + bias);
      result[8 * i + 6] +=
          x * ((((w3 & 0xc0) >> 6) + ((w4 & 0x7) << 2)) * scale + bias);
      result[8 * i + 7] += x * (((w4 & 0xf8) >> 3) * scale + bias);
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      uint8_t w0 = w[3 * i];
      uint8_t w1 = w[3 * i + 1];
      uint8_t w2 = w[3 * i + 2];

      result[4 * i] += x * ((w0 & 0x3f) * scale + bias);
      result[4 * i + 1] +=
          x * ((((w0 >> 6) & 0x03) + ((w1 & 0x0f) << 2)) * scale + bias);
      result[4 * i + 2] +=
          x * ((((w1 >> 4) & 0x0f) + ((w2 & 0x03) << 4)) * scale + bias);
      result[4 * i + 3] += x * (((w2 >> 2) & 0x3f) * scale + bias);
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      result[i] += x * (scale * w[i] + bias);
    }
  }
}

// Decode one quantized block (scale * q + bias) into w_local. W (the output
// pointer type) serves the threadgroup block loader or a thread-local decode.
template <typename U, int N, int bits, typename W>
inline void dequantize(const device uint8_t* w, U scale, U bias, W w_local) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  const float s = float(scale);
  const float b = float(bias);

  if (bits == 1) {
    float sc[8] = {
        s,
        s / 2.0f,
        s / 4.0f,
        s / 8.0f,
        s / 16.0f,
        s / 32.0f,
        s / 64.0f,
        s / 128.0f};
    for (int i = 0; i < (N / 8); i++) {
      w_local[8 * i] = static_cast<U>(sc[0] * (w[i] & 0x01) + b);
      w_local[8 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x02) + b);
      w_local[8 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x04) + b);
      w_local[8 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0x08) + b);
      w_local[8 * i + 4] = static_cast<U>(sc[4] * (w[i] & 0x10) + b);
      w_local[8 * i + 5] = static_cast<U>(sc[5] * (w[i] & 0x20) + b);
      w_local[8 * i + 6] = static_cast<U>(sc[6] * (w[i] & 0x40) + b);
      w_local[8 * i + 7] = static_cast<U>(sc[7] * (w[i] & 0x80) + b);
    }
  }

  else if (bits == 2) {
    float sc[4] = {s, s / 4.0f, s / 16.0f, s / 64.0f};
    for (int i = 0; i < (N / 4); i++) {
      w_local[4 * i] = static_cast<U>(sc[0] * (w[i] & 0x03) + b);
      w_local[4 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0x0c) + b);
      w_local[4 * i + 2] = static_cast<U>(sc[2] * (w[i] & 0x30) + b);
      w_local[4 * i + 3] = static_cast<U>(sc[3] * (w[i] & 0xc0) + b);
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (N / 8); i++) {
      w_local += 8 * i;
      w += 3 * i;

      w_local[0] = static_cast<U>((w[0] & 0x7) * s + b);
      w_local[1] = static_cast<U>(((w[0] & 0x38) >> 3) * s + b);
      w_local[2] =
          static_cast<U>((((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * s + b);
      w_local[3] = static_cast<U>(((w[1] & 0xe) >> 1) * s + b);
      w_local[4] = static_cast<U>(((w[1] & 0x70) >> 4) * s + b);
      w_local[5] =
          static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * s + b);
      w_local[6] = static_cast<U>(((w[2] & 0x1c) >> 2) * s + b);
      w_local[7] = static_cast<U>(((w[2] & 0xe0) >> 5) * s + b);
    }
  }

  else if (bits == 4) {
    float sc[2] = {s, s / 16.0f};
    for (int i = 0; i < (N / 2); i++) {
      w_local[2 * i] = static_cast<U>(sc[0] * (w[i] & 0x0f) + b);
      w_local[2 * i + 1] = static_cast<U>(sc[1] * (w[i] & 0xf0) + b);
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (N / 8); i++) {
      w_local += 8 * i;
      w += 5 * i;

      w_local[0] = static_cast<U>((w[0] & 0x1f) * s + b);
      w_local[1] =
          static_cast<U>((((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * s + b);
      w_local[2] = static_cast<U>(((w[1] & 0x7c) >> 2) * s + b);
      w_local[3] =
          static_cast<U>((((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * s + b);
      w_local[4] =
          static_cast<U>((((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * s + b);
      w_local[5] = static_cast<U>(((w[3] & 0x3e) >> 1) * s + b);
      w_local[6] =
          static_cast<U>((((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * s + b);
      w_local[7] = static_cast<U>(((w[4] & 0xf8) >> 3) * s + b);
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (N / 4); i++) {
      w_local += 4 * i;
      w += 3 * i;
      w_local[0] = static_cast<U>((w[0] & 0x3f) * s + b);
      w_local[1] =
          static_cast<U>((((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * s + b);
      w_local[2] =
          static_cast<U>((((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * s + b);
      w_local[3] = static_cast<U>(((w[2] >> 2) & 0x3f) * s + b);
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < N; i++) {
      w_local[i] = static_cast<U>(s * w[i] + b);
    }
  }
}

// Bias-free formats derive the bias from the scale: -scale/2 for 1-bit,
// -scale for 2-bit.
template <typename U, int bits, bool bias_free>
METAL_FUNC U sym_derived_bias(U scale) {
  static_assert(
      !bias_free || bits == 1 || bits == 2,
      "bias-free (symmetric) path is only defined for 1- and 2-bit formats");
  return bits == 1 ? U(-0.5f) * scale : -scale;
}

// Per-group bias for the affine kernels. An implied bias is f * scale, formed
// in T to match a bias materialized in the scales dtype.
template <typename U, typename T, int bits, bool bias_free, bool implied_bias>
METAL_FUNC U affine_bias(U scale, T f, T scale_t, const device T* bias) {
  static_assert(
      !(bias_free && implied_bias),
      "bias_free and implied_bias are mutually exclusive");
  return bias_free   ? sym_derived_bias<U, bits, bias_free>(scale)
      : implied_bias ? static_cast<U>(f * scale_t)
                     : (U)bias[0];
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short group_size,
    short bits,
    bool implied_bias = false,
    bool row_stride = false>
struct QuantizedBlockLoader {
  static_assert(
      BCOLS <= group_size,
      "The group size should be larger than the columns");
  static_assert(
      group_size % BCOLS == 0,
      "The group size should be divisible by the columns");
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  MLX_MTL_CONST short pack_factor = get_pack_factor<bits, 8>();
  MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short group_steps = group_size / BCOLS;

  MLX_MTL_CONST bool partial_cols = group_size % BCOLS != 0;

  static_assert(
      group_size % (n_reads * pack_factor) == 0,
      "The group size must be a multiple of the columns read per thread.");

  const int src_ld;
  const int tile_stride;
  short group_step_cnt;
  const int group_stride;
  // Rows of biases per tile step; group_stride unless row_stride ("_rs"
  // kernels, gemma4-qat#1973: QRowStrides gives each array's own row stride).
  const int bias_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  const device T* scales;
  const device T* biases;
  const T bias_factor; // implied bias: the single factor f (see affine_bias)

  QuantizedBlockLoader(
      const device uint8_t* src_,
      const device T* scales_,
      const device T* biases_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      const QRowStrides rs = QRowStrides{0, 0, 0}) thread
      : src_ld(src_ld_),
        tile_stride(
            reduction_dim
                ? BCOLS_PACKED* bytes_per_pack
                : (row_stride ? BROWS* rs.w
                              : BROWS * src_ld * bytes_per_pack / pack_factor)),
        group_step_cnt(0),
        group_stride(row_stride ? BROWS* rs.s : BROWS* src_ld / group_size),
        bias_stride(row_stride ? BROWS* rs.b : BROWS* src_ld / group_size),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ +
            (row_stride ? bi * rs.w
                        : bi * src_ld * bytes_per_pack / pack_factor) +
            bj * bytes_per_pack),
        scales(scales_ + (row_stride ? bi * rs.s : bi * src_ld / group_size)),
        biases(
            implied_bias ? biases_
                         : biases_ +
                    (row_stride ? bi * rs.b : bi * src_ld / group_size)),
        bias_factor(implied_bias ? biases_[0] : T(0)) {}

  T load_bias(T scale) const thread {
    return affine_bias<T, T, bits, false, implied_bias>(
        scale, bias_factor, scale, biases);
  }

  void load_unsafe() const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    T scale = *scales;
    T bias = load_bias(scale);
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          src + i * bytes_per_pack, scale, bias, dst + i * pack_factor);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    if (bi >= src_tile_dim.y) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    T scale = *scales;
    T bias = load_bias(scale);
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          (device uint8_t*)(src + i * bytes_per_pack),
          scale,
          bias,
          dst + i * pack_factor);
    }
  }

  void next() thread {
    src += tile_stride;
    if (reduction_dim == 1) {
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          scales++;
          if (!implied_bias) {
            biases++;
          }
        }
      } else {
        scales++;
        if (!implied_bias) {
          biases++;
        }
      }
    } else {
      scales += group_stride;
      if (!implied_bias) {
        biases += row_stride ? bias_stride : group_stride;
      }
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    int D,
    bool implied_bias = false>
METAL_FUNC void qmv_quad_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  constexpr int quads_per_simd = SIMD_SIZE / QUAD_SIZE;
  constexpr int pack_factor = 32 / bits;
  constexpr int values_per_thread = D / QUAD_SIZE;
  constexpr int packs_per_thread = values_per_thread / pack_factor;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  constexpr int results_per_quadgroup = 8;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_quadgroup] = {0};

  const T f = implied_bias ? biases[0] : T(0);

  // Adjust positions
  const int in_vec_size_w = in_vec_size / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * quads_per_simd * results_per_quadgroup + quad_gid;

  w += out_row * in_vec_size_w + quad_lid * packs_per_thread;
  scales += out_row * in_vec_size_g + quad_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + quad_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + quad_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

  for (int row = 0; row < results_per_quadgroup; row++) {
    auto wl = (const device uint8_t*)(w + row * in_vec_size_w * quads_per_simd);
    const device T* sl = scales + row * in_vec_size_g * quads_per_simd;
    const device T* bl = biases + row * in_vec_size_g * quads_per_simd;

    // Rows past out_vec_size occur only on a ragged last tile: skip their
    // scale and bias reads.
    if (row * quads_per_simd + out_row < out_vec_size) {
      U s = sl[0];
      U b = affine_bias<U, T, bits, false, implied_bias>(s, f, sl[0], bl);
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }
  }

  for (int row = 0; row < results_per_quadgroup; row++) {
    result[row] = quad_sum(result[row]);
    if (quad_lid == 0 && row * quads_per_simd + out_row < out_vec_size) {
      y[row * quads_per_simd] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool partial_rows = false,
    bool bias_free = false,
    bool implied_bias = false,
    bool row_stride = false>
METAL_FUNC void qmv_fast_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const QRowStrides rs = QRowStrides{0, 0, 0}) {
  // numen-tech/mlx#3: 1-bit uses 1 pack/thread (vpt=32) for occupancy
  // (~+11% decode).
  constexpr int packs_per_thread = bits <= 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const T f = implied_bias ? biases[0] : T(0);

  // Adjust positions
  const int in_vec_size_w =
      row_stride ? rs.w : in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = row_stride ? rs.s : in_vec_size / group_size;
  const int in_vec_size_b = row_stride ? rs.b : in_vec_size_g;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  // With partial rows the output size need not be a multiple of 8. Rows of the
  // last SIMD-group that fall past the output reuse the weights of the last
  // valid output row, so the reduction loop needs no per-row bounds check, and
  // are not stored.
  int last_row = results_per_simdgroup - 1;
  if constexpr (partial_rows) {
    if (out_row >= out_vec_size) {
      return;
    }
    last_row = min(last_row, out_vec_size - 1 - out_row);
  }

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_b + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  const int aligned_end = (in_vec_size / block_size) * block_size;

  for (int k = 0; k < aligned_end; k += block_size) {
    U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      int src = row;
      if constexpr (partial_rows) {
        src = min(row, last_row);
      }
      auto wl = (const device uint8_t*)(ws + src * in_vec_size_w);
      const device T* sl = scales + src * in_vec_size_g;
      const device T* bl = biases + src * in_vec_size_b;

      U s = sl[0];
      U b = affine_bias<U, T, bits, bias_free, implied_bias>(s, f, sl[0], bl);
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  // Partial last block: lanes starting past the row end read nothing and add 0.
  // The K gate keeps in_vec_size a multiple of values_per_thread.
  if (aligned_end < in_vec_size) {
    bool in_bounds =
        (aligned_end + static_cast<int>(simd_lid) * values_per_thread) <
        in_vec_size;
    if (in_bounds) {
      U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        int src = row;
        if constexpr (partial_rows) {
          src = min(row, last_row);
        }
        auto wl = (const device uint8_t*)(ws + src * in_vec_size_w);
        const device T* sl = scales + src * in_vec_size_g;
        const device T* bl = biases + src * in_vec_size_b;

        U s = sl[0];
        U b = affine_bias<U, T, bits, bias_free, implied_bias>(s, f, sl[0], bl);
        result[row] +=
            qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }
    }
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row <= last_row) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool bias_free = false,
    bool implied_bias = false,
    bool row_stride = false>
METAL_FUNC void qmv_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const QRowStrides rs = QRowStrides{0, 0, 0}) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int packs_per_thread = 1;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();

  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const T f = implied_bias ? biases[0] : T(0);

  // Adjust positions
  const int in_vec_size_w =
      row_stride ? rs.w : in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = row_stride ? rs.s : in_vec_size / group_size;
  const int in_vec_size_b = row_stride ? rs.b : in_vec_size_g;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

  if (out_row >= out_vec_size) {
    return;
  }

  // In this case we need to properly guard all our reads because there isn't
  // even 1 tile in the matrix
  if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
    ws +=
        out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += out_row * in_vec_size_b + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_b;

        U s = sl[0];
        U b = affine_bias<U, T, bits, bias_free, implied_bias>(s, f, sl[0], bl);
        result[row] +=
            qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      biases += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe<T, U, values_per_thread, bits>(
          x, x_thread, remaining);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_b;

        U s = sl[0];
        U b = affine_bias<U, T, bits, bias_free, implied_bias>(s, f, sl[0], bl);
        result[row] += qdot_safe<U, values_per_thread, bits>(
            wl, x_thread, s, b, sum, remaining);
      }
    }

    for (int row = 0;
         row < results_per_simdgroup && out_row + row < out_vec_size;
         row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }

  // In this case the last tile is moved back to redo some output values
  else {
    ws += used_out_row * in_vec_size_w +
        simd_lid * packs_per_thread * bytes_per_pack;
    scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += used_out_row * in_vec_size_b + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + used_out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_b;

        U s = sl[0];
        U b = affine_bias<U, T, bits, bias_free, implied_bias>(s, f, sl[0], bl);
        result[row] +=
            qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      biases += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      U sum = load_vector_safe<T, U, values_per_thread, bits>(
          x, x_thread, remaining);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_b;

        U s = sl[0];
        U b = affine_bias<U, T, bits, bias_free, implied_bias>(s, f, sl[0], bl);
        result[row] += qdot_safe<U, values_per_thread, bits>(
            wl, x_thread, s, b, sum, remaining);
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

// Row-reuse form of qmv_wide for 2/4/8-bit weights (8 values = bits bytes per
// lane slice). All 32 lanes split K in 8-value slices, so each lane loads its x
// slice once per step and reuses it across the simdgroup's `rows` output rows,
// and each decoded weight slice is reused across the vecs_per_tg vectors. Same
// grid as qmv_wide_impl. The host requires K % 256 == 0 (gemma4-qat#313).
template <
    typename T,
    int group_size,
    int bits,
    int vecs_per_tg,
    int rows,
    bool implied_bias = false,
    bool row_stride = false>
METAL_FUNC void qmv_wide_rr_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    const QRowStrides rs = QRowStrides{0, 0, 0}) {
  constexpr int num_simdgroups = 2;
  constexpr int vpt = 8;
  constexpr int step = vpt * SIMD_SIZE;

  typedef float U;

  const int row0 = tid.y * (rows * num_simdgroups) + rows * simd_gid;
  const int vec0 = tid.x * vecs_per_tg;
  const int in_vec_size_w = row_stride ? rs.w : in_vec_size * bits / 8;
  const int in_vec_size_g = row_stride ? rs.s : in_vec_size / group_size;
  const int in_vec_size_b = row_stride ? rs.b : in_vec_size_g;
  const T f = implied_bias ? biases[0] : T(0);

  U result[rows][vecs_per_tg];
#pragma unroll
  for (int r = 0; r < rows; r++) {
#pragma unroll
    for (int v = 0; v < vecs_per_tg; v++) {
      result[r][v] = 0;
    }
  }

  for (int k = simd_lid * vpt; k < in_vec_size; k += step) {
    U xr[vecs_per_tg][vpt];
#pragma unroll
    for (int v = 0; v < vecs_per_tg; v++) {
      const device T* xc = x + min(vec0 + v, M - 1) * in_vec_size + k;
#pragma unroll
      for (int i = 0; i < vpt; i++) {
        xr[v][i] = static_cast<U>(xc[i]);
      }
    }
    const int g = k / group_size;
#pragma unroll
    for (int r = 0; r < rows; r++) {
      const int rr = min(row0 + r, out_vec_size - 1);
      const device uint8_t* wc =
          (const device uint8_t*)w + rr * in_vec_size_w + k * bits / 8;
      const device T* srow = scales + rr * in_vec_size_g;
      const device T* brow = biases + rr * in_vec_size_b;
      U scale = srow[g];
      U bias = affine_bias<U, T, bits, false, implied_bias>(
          scale, f, srow[g], brow + g);
      U w_dq[vpt];
      dequantize<U, vpt, bits>(wc, scale, bias, w_dq);
#pragma unroll
      for (int v = 0; v < vecs_per_tg; v++) {
        U acc = 0;
#pragma unroll
        for (int i = 0; i < vpt; i++) {
          acc += xr[v][i] * w_dq[i];
        }
        result[r][v] += acc;
      }
    }
  }

#pragma unroll
  for (int r = 0; r < rows; r++) {
#pragma unroll
    for (int v = 0; v < vecs_per_tg; v++) {
      result[r][v] = simd_sum(result[r][v]);
    }
  }

  if (simd_lid == 0) {
#pragma unroll
    for (int r = 0; r < rows; r++) {
      if (row0 + r < out_vec_size) {
#pragma unroll
        for (int v = 0; v < vecs_per_tg; v++) {
          if (vec0 + v < M) {
            y[(vec0 + v) * out_vec_size + row0 + r] =
                static_cast<T>(result[r][v]);
          }
        }
      }
    }
  }
}

// Affine analog of fp_qmv_wide. Weights carry a scale and bias per group, so
// each group is decoded in 8-value sub-chunks (scale * q + bias, registers
// bounded for any group_size) and reused across the vecs_per_tg vectors.
template <
    typename T,
    int group_size,
    int bits,
    int vecs_per_tg,
    int k_lanes,
    bool implied_bias = false,
    bool row_stride = false>
METAL_FUNC void qmv_wide_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const QRowStrides rs = QRowStrides{0, 0, 0}) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = SIMD_SIZE / k_lanes;
  constexpr int sub = 8; // values per sub-chunk (== bits bytes, byte-aligned)

  typedef float U;

  const short k_lane = simd_lid % k_lanes;
  const short sg_row = simd_lid / k_lanes;

  const int out_row = tid.y * (results_per_simdgroup * num_simdgroups) +
      results_per_simdgroup * simd_gid + sg_row;
  const int vec0 = tid.x * vecs_per_tg;

  const int row = min(out_row, out_vec_size - 1);

  const int in_vec_size_w = in_vec_size * bits / 8; // bytes per weight row
  const int in_vec_size_g = in_vec_size / group_size;
  const device uint8_t* wrow =
      (const device uint8_t*)w + row * (row_stride ? rs.w : in_vec_size_w);
  const device T* srow = scales + row * (row_stride ? rs.s : in_vec_size_g);
  const device T* brow = biases + row * (row_stride ? rs.b : in_vec_size_g);
  const T f = implied_bias ? biases[0] : T(0);

  const device T* xv[vecs_per_tg];
  for (int v = 0; v < vecs_per_tg; v++) {
    xv[v] = x + min(vec0 + v, M - 1) * in_vec_size;
  }

  U result[vecs_per_tg] = {0};

  // Each lane reduces a strided subset of the row's groups: decode the group in
  // 8-value sub-chunks and reuse each chunk across the streamed vectors.
  for (int g = k_lane; g < in_vec_size_g; g += k_lanes) {
    U scale = srow[g];
    U bias = affine_bias<U, T, bits, false, implied_bias>(
        scale, f, srow[g], brow + g);
#pragma unroll
    for (int sc = 0; sc < group_size / sub; sc++) {
      const int k0 = g * group_size + sc * sub;
      const device uint8_t* wc = wrow + k0 * bits / 8;
      U w_dq[sub];
      dequantize<U, sub, bits>(wc, scale, bias, w_dq);
#pragma unroll
      for (int v = 0; v < vecs_per_tg; v++) {
        const device T* xc = xv[v] + k0;
        U acc = 0;
#pragma unroll
        for (int i = 0; i < sub; i++) {
          acc += static_cast<U>(xc[i]) * w_dq[i];
        }
        result[v] += acc;
      }
    }
  }

  // Reduce each vector's partial over its k_lanes with a shuffle ladder:
  // simd_sum would mix the results_per_simdgroup rows a simdgroup spans.
  for (int v = 0; v < vecs_per_tg; v++) {
    if constexpr (k_lanes >= 32) {
      result[v] += simd_shuffle_down(result[v], 16);
    }
    if constexpr (k_lanes >= 16) {
      result[v] += simd_shuffle_down(result[v], 8);
    }
    if constexpr (k_lanes >= 8) {
      result[v] += simd_shuffle_down(result[v], 4);
    }
    if constexpr (k_lanes >= 4) {
      result[v] += simd_shuffle_down(result[v], 2);
    }
    if constexpr (k_lanes >= 2) {
      result[v] += simd_shuffle_down(result[v], 1);
    }
  }

  if (k_lane == 0 && out_row < out_vec_size) {
    for (int v = 0; v < vecs_per_tg; v++) {
      if (vec0 + v < M) {
        y[(vec0 + v) * out_vec_size + out_row] = static_cast<T>(result[v]);
      }
    }
  }
}

template <
    typename T,
    const int group_size,
    const int bits,
    bool implied_bias = false,
    bool row_stride = false>
METAL_FUNC void qvm_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const int in_vec_size,
    const int out_vec_size,
    const int in_vec_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const QRowStrides rs = QRowStrides{0, 0, 0}) {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  constexpr int tn = 32 / pack_factor;
  constexpr int block_size = SIMD_SIZE;

  using W_T =
      typename ConditionalType<power_of_2_bits, uint32_t, uint8_t>::type;
  const device W_T* ws = (const device W_T*)w;

  typedef float U;
  typedef struct {
    W_T wi[tn * bytes_per_pack];
  } vec_w;

  thread vec_w w_local;
  thread U result[tn * pack_factor] = {0};
  thread U scale = 1;
  thread U bias = 0;
  thread U x_local = 0;

  const T f = implied_bias ? biases[0] : T(0);

  // Adjust positions
  // rs.w is in bytes; ws steps in W_T.
  const int out_vec_size_w = row_stride
      ? rs.w / static_cast<int>(sizeof(W_T))
      : out_vec_size * bytes_per_pack / pack_factor;
  const int out_vec_size_g = row_stride ? rs.s : out_vec_size / group_size;
  const int out_vec_size_b = row_stride ? rs.b : out_vec_size_g;
  int out_col = pack_factor * tn * (tid.y * num_simdgroups + simd_gid);
  ws += out_col * bytes_per_pack / pack_factor + simd_lid * out_vec_size_w;
  scales += out_col / group_size + simd_lid * out_vec_size_g;
  biases += out_col / group_size + simd_lid * out_vec_size_b;
  x += tid.x * in_vec_stride + simd_lid;
  y += tid.x * out_vec_size + out_col;

  if (out_col >= out_vec_size) {
    return;
  }

  // Loop over in_vec in blocks of block_size
  int remaining = in_vec_size % block_size;
  if (remaining == 0) {
    for (int i = 0; i < in_vec_size; i += block_size) {
      x_local = *x;
      scale = *scales;
      bias = affine_bias<U, T, bits, false, implied_bias>(
          scale, f, *scales, biases);
      w_local = *((device vec_w*)ws);
      qouter<U, tn * pack_factor, bits>(
          (thread uint8_t*)&w_local, x_local, scale, bias, result);

      x += block_size;
      scales += block_size * out_vec_size_g;
      biases += block_size * out_vec_size_b;
      ws += block_size * out_vec_size_w;
    }
  } else {
    for (int i = block_size; i < in_vec_size; i += block_size) {
      x_local = *x;
      scale = *scales;
      bias = affine_bias<U, T, bits, false, implied_bias>(
          scale, f, *scales, biases);
      w_local = *((device vec_w*)ws);

      qouter<U, tn * pack_factor, bits>(
          (thread uint8_t*)&w_local, x_local, scale, bias, result);

      x += block_size;
      scales += block_size * out_vec_size_g;
      biases += block_size * out_vec_size_b;
      ws += block_size * out_vec_size_w;
    }
    if (static_cast<int>(simd_lid) < remaining) {
      x_local = *x;
      scale = *scales;
      bias = affine_bias<U, T, bits, false, implied_bias>(
          scale, f, *scales, biases);
      w_local = *((device vec_w*)ws);
    } else {
      x_local = 0;
      scale = 0;
      bias = 0;
    }
    qouter<U, tn * pack_factor, bits>(
        (thread uint8_t*)&w_local, x_local, scale, bias, result);
  }

// Accumulate in the simdgroup
#pragma clang loop unroll(full)
  for (int k = 0; k < tn * pack_factor; k++) {
    result[k] = simd_sum(result[k]);
  }

  // Store the result
  if (simd_lid == 0) {
#pragma clang loop unroll(full)
    for (int k = 0; k < tn * pack_factor; k++) {
      y[k] = static_cast<T>(result[k]);
    }
  }
}

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    typename U = T,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32,
    bool implied_bias = false,
    bool row_stride = false>
METAL_FUNC void qmm_t_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device U* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& K_eff,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const QRowStrides rs = QRowStrides{0, 0, 0}) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  // Instantiate the appropriate BlockMMA and Loader
  using mma_t = mlx::steel::
      BlockMMA<T, U, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      implied_bias,
      row_stride>;

  // Set the block
  const int K_w = row_stride ? rs.w : K * bytes_per_pack / pack_factor;
  const int K_g = row_stride ? rs.s : K / group_size;
  const int K_b = row_stride ? rs.b : K_g;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += y_col * K_g;
  if (!implied_bias) {
    biases += y_col * K_b;
  }
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid, rs);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <
    typename T,
    const int group_size,
    const int bits,
    const int BM = 32,
    const int BK = 32,
    const int BN = 32,
    bool implied_bias = false,
    bool row_stride = false>
METAL_FUNC void qmm_n_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const QRowStrides rs = QRowStrides{0, 0, 0}) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  // Instantiate the appropriate BlockMMA and Loader
  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, false, BK_padded, BN_padded>;
  using loader_x_t = mlx::steel::
      BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE, 1, 4>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      0,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      implied_bias,
      row_stride>;

  auto wl = (const device uint8_t*)w;

  // Set the block
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  x += y_row * static_cast<int64_t>(K);
  wl += y_col * bytes_per_pack / pack_factor;
  scales += y_col / group_size;
  if (!implied_bias) {
    biases += y_col / group_size;
  }
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  const short num_els = min(BM, M - y_row);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, biases, N, Ws, simd_gid, simd_lid, rs);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, num_els));
      loader_w.load_safe(short2(BN, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, BM));
      loader_w.load_safe(short2(BN, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM) {
    mma_op.store_result_safe(y, N, short2(BN, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <typename T>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device T*& scales,
    const device T*& biases,
    device T*& y,
    int output_stride,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int64_t* b_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx = tid.z;
  uint32_t w_idx = tid.z;
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
    biases += w_idx * b_strides[0];
  } else {
    ulong3 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, b_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
    biases += idx.z;
  }
  y += tid.z * output_stride;
}

template <typename T>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device T*& scales,
    const device T*& biases,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    int output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int64_t* b_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx;
  uint32_t w_idx;
  if (batch_ndims == 1) {
    x_idx = lhs_indices[tid.z * lhs_strides[0]];
    w_idx = rhs_indices[tid.z * rhs_strides[0]];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        tid.z, batch_shape, lhs_strides, rhs_strides, batch_ndims);
    x_idx = lhs_indices[idx.x];
    w_idx = rhs_indices[idx.y];
  }
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
    biases += w_idx * b_strides[0];
  } else {
    ulong3 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, b_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
    biases += idx.z;
  }
  y += tid.z * output_stride;
}

// `implied_bias`: `biases` holds one factor f and the bias is f * scale. Zero
// b_strides keep the pointer on f.
template <
    typename T,
    int group_size,
    int bits,
    int D,
    bool batched,
    bool implied_bias = false>
[[kernel]] void affine_qmv_quad(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  qmv_quad_impl<T, group_size, bits, D, implied_bias>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      quad_gid,
      quad_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool batched,
    bool partial_rows = false,
    int results_per_simdgroup = 4,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qmv_fast(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qmv_fast_impl<
      T,
      group_size,
      bits,
      partial_rows,
      /*bias_free=*/false,
      implied_bias,
      row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid,
      rs);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool batched,
    bool partial_rows = false, // unused
    int results_per_simdgroup = 4,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qmv(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qmv_impl<T, group_size, bits, /*bias_free=*/false, implied_bias, row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid,
      rs);
}

// Bias-free decode kernels: same buffer layout as affine_qmv* with the biases
// slot (buffer 2) unbound; the bias comes from sym_derived_bias.
template <
    typename T,
    int group_size,
    int bits,
    // Unused (shared qmv instantiation macro and kname scheme):
    bool has_global_scale,
    bool batched,
    bool partial_rows = false,
    int results_per_simdgroup = 4>
[[kernel]] void affine_sym_qmv_fast(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const device T* biases = scales; // dummy; never dereferenced when bias_free
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        s_strides,
        tid);
  }
  qmv_fast_impl<T, group_size, bits, partial_rows, /*bias_free=*/true>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    // Unused (shared qmv instantiation macro and kname scheme):
    bool has_global_scale,
    bool batched,
    bool partial_rows = false,
    int results_per_simdgroup = 4>
[[kernel]] void affine_sym_qmv(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const device T* biases = scales; // dummy; never dereferenced when bias_free
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        s_strides,
        tid);
  }
  qmv_impl<T, group_size, bits, /*bias_free=*/true>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    int vecs_per_tg,
    int k_lanes,
    bool batched,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qmv_wide(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int64_t* b_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qmv_wide_impl<
      T,
      group_size,
      bits,
      vecs_per_tg,
      k_lanes,
      implied_bias,
      row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      M,
      tid,
      simd_gid,
      simd_lid,
      rs);
}

// SIMT quantized GEMM for the Apple6 (A13) MMA-free route (gemma4-qat#991).
//
// y[M, N] = x[M, K] . dequant(w)[N, K]^T without simdgroup matrices. A
// threadgroup of 128 threads owns a BM x BN output tile. For every BK slice of
// K it (1) stages the x tile (BM x BK) and (2) dequantizes the weight tile
// (BN x BK) ONCE into threadgroup memory, then every thread multiplies a TM x
// TN register block out of those two tiles. The weights are decoded once per
// BM rows (qmv_wide decodes them once per 4-7 rows) and each threadgroup read
// feeds (TM * TN) / (TM + TN) FMAs, where qmv_wide issues one device load per
// FMA. Host requirements (qgemm_simt_ok): non-batched, K % BK == 0,
// group_size % BK == 0, bits in {2, 4, 8}, TN == 4, TM in {2, 4}.
//
// Every induction variable is `uint` (never a signed `short`: the A14 compiler
// miscompiles those in threadgroup-store loops, gemma4-qat#935).
template <
    typename T,
    int group_size,
    int bits,
    int BM,
    int BN,
    int BK,
    int TM,
    int TN,
    bool implied_bias = false>
METAL_FUNC void qgemm_simt_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& K_,
    const constant int& N_,
    const constant int& M_,
    threadgroup float* As,
    threadgroup float* Ws,
    uint3 tid,
    uint lid) {
  constexpr uint NT = 128;
  static_assert((BM / TM) * (BN / TN) == NT, "tile does not match 128 threads");
  static_assert(
      TN == 4 && (TM == 4 || TM == 2), "register block is 4x4 or 2x4");
  static_assert(NT % BM == 0 && BK % (NT / BM) == 0, "x tile split");
  static_assert(NT % BN == 0 && BK % (NT / BN) == 0, "w tile split");
  static_assert(bits == 2 || bits == 4 || bits == 8, "2/4/8-bit only");
  static_assert(group_size % BK == 0, "a K slice must lie inside one group");

  typedef float U;

  const uint K = uint(K_);
  const uint N = uint(N_);
  const uint M = uint(M_);
  const uint m0 = tid.y * uint(BM);
  const uint n0 = tid.x * uint(BN);

  // Compute coordinates: thread (tm, tn) owns output rows m0 + tm * TM + i and
  // columns n0 + tn * TN + j.
  constexpr uint TNC = uint(BN / TN);
  const uint tn = lid % TNC;
  const uint tm = lid / TNC;

  // x tile: thread (xm, xs) stages row xm, columns [xs * XKP, (xs + 1) * XKP)
  // of the slice, written transposed (As[k][m]) so lanes of a simdgroup hit
  // consecutive addresses.
  constexpr uint XSEG = NT / uint(BM);
  constexpr uint XKP = uint(BK) / XSEG;
  const uint xm = lid % uint(BM);
  const uint xs = lid / uint(BM);
  const device T* xrow = x + min(m0 + xm, M - 1) * K + xs * XKP;

  // w tile: thread (wn, ws) decodes row wn, columns [ws * WKP, (ws + 1) * WKP)
  // of the slice into Ws[k][n].
  constexpr uint WSEG = NT / uint(BN);
  constexpr uint WKP = uint(BK) / WSEG;
  const uint wn = lid % uint(BN);
  const uint ws = lid / uint(BN);
  const uint wrow_n = min(n0 + wn, N - 1);
  const uint groups = K / uint(group_size);
  const device uint8_t* wrow = (const device uint8_t*)w +
      wrow_n * (K * uint(bits) / 8) + (ws * WKP) * uint(bits) / 8;
  const device T* srow = scales + wrow_n * groups;
  const device T* brow = biases + wrow_n * groups;
  const T f = implied_bias ? biases[0] : T(0);

  U acc[TM][TN];
#pragma unroll
  for (uint i = 0; i < uint(TM); i++) {
#pragma unroll
    for (uint j = 0; j < uint(TN); j++) {
      acc[i][j] = 0;
    }
  }

  for (uint k0 = 0; k0 < K; k0 += uint(BK)) {
#pragma unroll
    for (uint i = 0; i < XKP; i++) {
      As[(xs * XKP + i) * uint(BM) + xm] = static_cast<U>(xrow[k0 + i]);
    }
    {
      const uint g = (k0 + ws * WKP) / uint(group_size);
      const U scale = srow[g];
      const U bias = affine_bias<U, T, bits, false, implied_bias>(
          scale, f, srow[g], brow + g);
      U wl[WKP];
      dequantize<U, int(WKP), bits>(
          wrow + k0 * uint(bits) / 8, scale, bias, wl);
#pragma unroll
      for (uint i = 0; i < WKP; i++) {
        Ws[(ws * WKP + i) * uint(BN) + wn] = wl[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0; kk < uint(BK); kk++) {
      U a[TM];
      if constexpr (TM == 4) {
        const float4 av =
            *(const threadgroup float4*)(As + kk * uint(BM) + tm * 4);
        a[0] = av.x;
        a[1] = av.y;
        a[2] = av.z;
        a[3] = av.w;
      } else {
        const float2 av =
            *(const threadgroup float2*)(As + kk * uint(BM) + tm * 2);
        a[0] = av.x;
        a[1] = av.y;
      }
      const float4 bv =
          *(const threadgroup float4*)(Ws + kk * uint(BN) + tn * 4);
#pragma unroll
      for (uint i = 0; i < uint(TM); i++) {
        acc[i][0] = fma(a[i], bv.x, acc[i][0]);
        acc[i][1] = fma(a[i], bv.y, acc[i][1]);
        acc[i][2] = fma(a[i], bv.z, acc[i][2]);
        acc[i][3] = fma(a[i], bv.w, acc[i][3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (uint i = 0; i < uint(TM); i++) {
    const uint m = m0 + tm * uint(TM) + i;
    if (m < M) {
#pragma unroll
      for (uint j = 0; j < uint(TN); j++) {
        const uint n = n0 + tn * uint(TN) + j;
        if (n < N) {
          y[m * N + n] = static_cast<T>(acc[i][j]);
        }
      }
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    int BM,
    int BN,
    int BK,
    int TM,
    int TN,
    bool implied_bias = false>
[[kernel]] void affine_qgemm_simt(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  // float4 storage keeps both tiles 16-byte aligned for the vector reads.
  threadgroup float4 as4[BK * BM / 4];
  threadgroup float4 ws4[BK * BN / 4];
  qgemm_simt_impl<T, group_size, bits, BM, BN, BK, TM, TN, implied_bias>(
      w,
      scales,
      biases,
      x,
      y,
      K,
      N,
      M,
      (threadgroup float*)as4,
      (threadgroup float*)ws4,
      tid,
      lid);
}

// Row-reuse affine qmv_wide (gemma4-qat#313): 2/4/8-bit, K % 256 == 0. Same
// buffers and grid as affine_qmv_wide with k_lanes = 8: SIMD_SIZE / 8 = 4 rows
// per simdgroup, 8 output rows per threadgroup.
template <
    typename T,
    int group_size,
    int bits,
    int vecs_per_tg,
    bool batched,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qmv_wide_rr(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int64_t* b_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qmv_wide_rr_impl<
      T,
      group_size,
      bits,
      vecs_per_tg,
      SIMD_SIZE / 8,
      implied_bias,
      row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      M,
      tid,
      simd_gid,
      simd_lid,
      rs);
}

// ml-explore/mlx#4787's affine_qmv_mma, with the fork's implied-bias ("_ib")
// twin (numen-tech/gemma4-qat#1701).
template <
    typename T,
    int group_size,
    int bits,
    int WK,
    int BN,
    int TM,
    bool implied_bias = false>
[[kernel]] void affine_qmv_mma(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BN % 8 == 0, "BN should be divisible by 8");
  static_assert(TM == 1 || TM == 2, "qmv_mma takes at most 16 rows");
  static_assert(
      (bits >= 2 && bits <= 8 && bits != 7) &&
          (group_size == 32 || group_size == 64 || group_size == 128),
      "qmv_mma reads 2 to 8 bits (not 7) at group sizes 32, 64 and 128");

  using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
  using frag_t = typename Frag::frag_type;
  constexpr int BK = 128;
  constexpr short TN = BN / 8;
  // The lane's 32 values take bits words
  constexpr short words = bits;
  constexpr uint mask = (1 << bits) - 1;

  const short2 coord = Frag::get_coord(simd_lid);
  const short fn = coord.x;
  const short fm = coord.y;
  const int row_bytes = K / 8 * bits;
  const int row_scales = K / group_size;

  const int y_col = tid.x * BN;
  auto wl = (const device uint8_t*)w +
      (y_col + fm) * static_cast<int64_t>(row_bytes) + 2 * fn * bits;
  const int64_t s_off =
      (y_col + fm) * static_cast<int64_t>(row_scales) + 16 * fn / group_size;
  // An implied bias is one factor f, the group's bias f * scale formed in T as
  // affine_bias does, so it matches a materialized bias.
  const T f = implied_bias ? biases[0] : T(0);
  scales += s_off;
  if (!implied_bias) {
    biases += s_off;
  }
  x += fn * static_cast<int64_t>(K) + 16 * fm;

  bool x_rows[TM][2];
  frag_t C[TN][TM];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) {
      x_rows[mt][j] = 8 * mt + fn + j < M;
    }
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      C[t][mt] = frag_t(0);
    }
  }

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[TM][2][2];
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TM; mt++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 2; j++) {
        const device T* xr = x + (8 * mt + j) * static_cast<int64_t>(K) + k;
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          xs[mt][j][h] = x_rows[mt][j] ? *(const device vec<T, 8>*)(xr + 8 * h)
                                       : vec<T, 8>(0);
        }
      }
    }
    uint ws[TN][words];
    float sc[TN];
    float bs[TN];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      const device uint8_t* wt =
          wl + 8 * t * static_cast<int64_t>(row_bytes) + k / 8 * bits;
      if constexpr (words % 4 == 0) {
        STEEL_PRAGMA_UNROLL
        for (short l = 0; l < words; l += 4) {
          const uint4 v = *(const device uint4*)(wt + 4 * l);
          ws[t][l] = v.x;
          ws[t][l + 1] = v.y;
          ws[t][l + 2] = v.z;
          ws[t][l + 3] = v.w;
        }
      } else if constexpr (words % 2 == 0) {
        STEEL_PRAGMA_UNROLL
        for (short l = 0; l < words; l += 2) {
          const uint2 v = *(const device uint2*)(wt + 4 * l);
          ws[t][l] = v.x;
          ws[t][l + 1] = v.y;
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short l = 0; l < words; l++) {
          ws[t][l] = ((const device uint*)wt)[l];
        }
      }
      const int64_t si =
          8 * t * static_cast<int64_t>(row_scales) + k / group_size;
      sc[t] = float(scales[si]);
      bs[t] = implied_bias ? float(T(f * scales[si])) : float(biases[si]);
    }

    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < 4; g++) {
      frag_t b[4][TM];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        const short f = 4 * g + i;
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; mt++) {
          b[i][mt] = frag_t(
              float(xs[mt][0][f / 8][f % 8]), float(xs[mt][1][f / 8][f % 8]));
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        // p[i] holds weights 4g+i and 16+4g+i of the lane. With 0x6400 set
        // each half reads as 1024 + q, and taking 1024 off again is exact.
        uint p[4];
        if constexpr (bits == 4) {
          const uint lo = ws[t][g / 2];
          const uint hi = ws[t][2 + g / 2];
          const uint q = (g % 2) == 0 ? (lo & 0xffff) | (hi << 16)
                                      : (lo >> 16) | (hi & 0xffff0000);
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 4; i++) {
            p[i] = (q >> (4 * i)) & 0x000f000f;
          }
        } else if constexpr (bits == 8) {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 4; i++) {
            p[i] = ((ws[t][g] >> (8 * i)) & 0xff) |
                (((ws[t][4 + g] >> (8 * i)) & 0xff) << 16);
          }
        } else {
          // Values 4g to 4g+3 and 16+4g to 16+4g+3, which can span two words
          uint q[2];
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const short bit = (16 * h + 4 * g) * bits;
            const short word = bit / 32;
            const short shift = bit % 32;
            q[h] = ws[t][word] >> shift;
            if (shift + 4 * bits > 32) {
              q[h] |= ws[t][word + 1] << (32 - shift);
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 4; i++) {
            p[i] = ((q[0] >> (bits * i)) & mask) |
                (((q[1] >> (bits * i)) & mask) << 16);
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; i++) {
          const half2 v = as_type<half2>(p[i] | 0x64006400) - half2(1024.0h);
          frag_t a(
              fma(float(v.x), sc[t], bs[t]), fma(float(v.y), sc[t], bs[t]));
          STEEL_PRAGMA_UNROLL
          for (short mt = 0; mt < TM; mt++) {
            Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
          }
        }
      }
    }
  }

  constexpr int tile_elems = TN * TM * 2;
  threadgroup float Ps[(WK - 1) * tile_elems * 32];
  if (simd_gid > 0) {
    threadgroup float* p = Ps + (simd_gid - 1) * tile_elems * 32 + simd_lid;
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      STEEL_PRAGMA_UNROLL
      for (short mt = 0; mt < TM; mt++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; j++) {
          p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int s = 0; s < WK - 1; s++) {
      const threadgroup float* p = Ps + s * tile_elems * 32 + simd_lid;
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; mt++) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 2; j++) {
            C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
          }
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TM; mt++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 2; j++) {
        if (x_rows[mt][j]) {
          device T* yr =
              y + (8 * mt + fn + j) * static_cast<int64_t>(N) + y_col + fm;
          STEEL_PRAGMA_UNROLL
          for (short t = 0; t < TN; t++) {
            yr[8 * t] = static_cast<T>(C[t][mt][j]);
          }
        }
      }
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool batched,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qvm(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qvm_impl<T, group_size, bits, implied_bias, row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      in_vec_size,
      tid,
      simd_gid,
      simd_lid,
      rs);
}

template <
    typename T,
    const int group_size,
    const int bits,
    int split_k = 32,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qvm_splitk(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& x_batch_ndims [[buffer(7)]],
    const constant int* x_shape [[buffer(8)]],
    const constant int64_t* x_strides [[buffer(9)]],
    const constant int& w_batch_ndims [[buffer(10)]],
    const constant int* w_shape [[buffer(11)]],
    const constant int64_t* w_strides [[buffer(12)]],
    const constant int64_t* s_strides [[buffer(13)]],
    const constant int64_t* b_strides [[buffer(14)]],
    const constant int& final_block_size [[buffer(15)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      y,
      out_vec_size * M,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);

  // When (in_vec_size % split_k != 0) the final block needs to be smaller
  int in_vec_size_adj =
      tid.z % split_k == split_k - 1 ? final_block_size : in_vec_size;

  // The in_vec_stride is the full K dimension, not the partition size
  int in_vec_stride = (split_k - 1) * in_vec_size + final_block_size;

  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qvm_impl<T, group_size, bits, implied_bias, row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size_adj,
      out_vec_size,
      in_vec_stride,
      tid,
      simd_gid,
      simd_lid,
      rs);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool aligned_N,
    bool batched,
    int BM = 32,
    int BK = 32,
    int BN = 32,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qmm_t(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& x_batch_ndims [[buffer(8)]],
    const constant int* x_shape [[buffer(9)]],
    const constant int64_t* x_strides [[buffer(10)]],
    const constant int& w_batch_ndims [[buffer(11)]],
    const constant int* w_shape [[buffer(12)]],
    const constant int64_t* w_strides [[buffer(13)]],
    const constant int64_t* s_strides [[buffer(14)]],
    const constant int64_t* b_strides [[buffer(15)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  if (batched) {
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }
  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qmm_t_impl<
      T,
      group_size,
      bits,
      aligned_N,
      T,
      BM,
      BK,
      BN,
      implied_bias,
      row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      K,
      tid,
      lid,
      simd_gid,
      simd_lid,
      rs);
}

// NAX (Metal 4 tensor ops) body for affine_qmm_t_splitk: 2/4/8-bit, group
// size 32/64/128, FP32 and FP16 activations (verify widths: the host sends
// M >= 13 here with 32-row tiles). The threadgroup keeps the host's work
// split: 32 weight rows (tid.x), one 32-row M tile (tid.y), one K partition
// (tid.z). Each 16-wide K step is one 16x32x16 matmul2d per 16 rows of M:
// A = input rows, B = the 32 weight rows dequantized straight into the
// right-operand fragment, so each weight is decoded once for all rows. The 4
// simdgroups take every 4th quantization group of the partition; their
// partials are summed through threadgroup memory (Xs / Ws, unused on this
// path). Fragment layout, descriptor and cooperative-tensor copies follow
// steel/gemm/nax.h (BaseNAXFrag::get_coord / mma) as used by qmm_t_nax.
// Products run at the tensor unit's FP32-input precision (TF32-class, like
// qmm_t_nax), not the FP32 FMAs of the SIMD path.
//
// Only a source that asks for it compiles the body and its
// <MetalPerformancePrimitives> include: the JIT source of a `_nax_true`
// split-K kernel (get_quantized_splitk_nax_kernel), which the host builds only
// on a GPU with NAX, and the precompiled quantized.metal. Every other JIT
// quantized kernel, on every GPU, compiles the source it did before this body
// existed (numen-tech/gemma4-qat#315).
#if defined(MLX_QMM_SPLITK_NAX_SOURCE) && defined(__METAL_VERSION__) && \
    (__METAL_VERSION__ >= 400) && defined(__has_include)
#if __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#define MLX_QMM_SPLITK_NAX 1
#endif
#endif
#ifdef MLX_QMM_SPLITK_NAX
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <typename U>
using splitk_nax_frag_t = typename metal::vec<U, 8>;

// C[16 x 32] += A[16 x 16] * B[32 x 16]^T; B arrives as two 16x16 fragments.
template <typename U>
METAL_FUNC void splitk_nax_mma(
    thread splitk_nax_frag_t<U>& Cn0,
    thread splitk_nax_frag_t<U>& Cn1,
    const thread splitk_nax_frag_t<U>& A,
    const thread splitk_nax_frag_t<U>& Bn0,
    const thread splitk_nax_frag_t<U>& Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<U, U, U>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<U, U, U>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      U>();

#pragma unroll
  for (short i = 0; i < 8; i++) {
    ct_a[i] = A[i];
  }
#pragma unroll
  for (short i = 0; i < 8; i++) {
    ct_b[i] = Bn0[i];
    ct_b[8 + i] = Bn1[i];
  }
#pragma unroll
  for (short i = 0; i < 8; i++) {
    ct_c[i] = Cn0[i];
    ct_c[8 + i] = Cn1[i];
  }

  gemm_op.run(ct_a, ct_b, ct_c);

#pragma unroll
  for (short i = 0; i < 8; i++) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8 + i];
  }
}

// kHalves = 1: rows [0, 16) of the tile; 2: rows [0, 32). `y` is this K
// partition's fp32 partial (the fork's split-K sums partials in fp32 and
// rounds once); `implied_bias`: `biases` holds the one factor f, bias = f * s.
template <
    typename T,
    int group_size,
    int bits,
    int kHalves,
    bool implied_bias = false>
METAL_FUNC void qmm_t_splitk_nax_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device float* y,
    const int K,
    const int N,
    const int rows,
    const int k_partition_size,
    const int row0,
    uint simd_gid,
    uint simd_lid,
    threadgroup float* red0,
    threadgroup float* red1) {
  constexpr int kStep = 16; // K per matmul2d
  constexpr int kSimd = 4; // simdgroups per threadgroup (host 32 x 2 x 2)
  typedef float U;

  const int K_w = K * bits / 8;
  const int K_g = K / group_size;
  const int n_groups = k_partition_size / group_size;

  // Fragment coordinate of this lane (BaseNAXFrag::get_coord): elements 0..3
  // sit at (fm, fn..fn+3), elements 4..7 at (fm + 8, fn..fn+3).
  const short qid = simd_lid >> 2;
  const short fm = ((qid & 4) | ((simd_lid >> 1) & 3));
  const short fn = ((qid & 2) | (simd_lid & 1)) * 4;

  // A rows are input rows of this tile; rows past `rows` are clamped and
  // never stored.
  const device T* xa[2 * kHalves];
#pragma unroll
  for (int h = 0; h < 2 * kHalves; h++) {
    xa[h] = x + min(int(fm) + 8 * h, rows - 1) * K + fn;
  }

  // B rows are weight rows row0 + fm + 8 * j (j = 0, 1 -> Bn0; 2, 3 -> Bn1).
  const device uint8_t* wr[4];
  const device T* sr[4];
  const device T* br[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int rr = min(row0 + fm + 8 * j, N - 1);
    wr[j] = (const device uint8_t*)w + rr * K_w + fn * bits / 8;
    sr[j] = scales + rr * K_g;
    br[j] = implied_bias ? biases : biases + rr * K_g;
  }
  const T bias_factor = implied_bias ? biases[0] : T(0);

  splitk_nax_frag_t<U> C[2 * kHalves];
#pragma unroll
  for (int h = 0; h < 2 * kHalves; h++) {
    C[h] = splitk_nax_frag_t<U>(0);
  }

  for (int g = simd_gid; g < n_groups; g += kSimd) {
    U s[4];
    U b[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      s[j] = static_cast<U>(sr[j][g]);
      // An implied bias is rounded to T like the SIMD body's affine_bias.
      b[j] = implied_bias
          ? static_cast<U>(static_cast<T>(bias_factor * sr[j][g]))
          : static_cast<U>(br[j][g]);
    }
    for (int kk = 0; kk < group_size; kk += kStep) {
      const int k = g * group_size + kk;
      splitk_nax_frag_t<U> B0;
      splitk_nax_frag_t<U> B1;

      volatile int compiler_barrier;

      U w_dq[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        dequantize<U, 4, bits>(wr[j] + k * bits / 8, s[j], b[j], w_dq[j]);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        B0[i] = w_dq[0][i];
        B0[4 + i] = w_dq[1][i];
        B1[i] = w_dq[2][i];
        B1[4 + i] = w_dq[3][i];
      }

#pragma unroll
      for (int hh = 0; hh < kHalves; hh++) {
        splitk_nax_frag_t<U> A;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          A[i] = static_cast<U>(xa[2 * hh][k + i]);
          A[4 + i] = static_cast<U>(xa[2 * hh + 1][k + i]);
        }
        splitk_nax_mma<U>(C[2 * hh], C[2 * hh + 1], A, B0, B1);
      }

      (void)compiler_barrier;
    }
  }

  // Few-row path: three disjoint partial arrays fit in the existing Xs/Ws.
  // Keep the baseline pairwise addition order: (C0 + C1) + (C2 + C3).
  // It needs 2 * 16 * SIMD_SIZE floats in red0, which only the FP32-typed
  // Xs holds; an FP16-typed tile takes the tree reduction below, which sums
  // in the same order within 8 * SIMD_SIZE floats per half.
  if constexpr (kHalves == 1 && sizeof(T) == sizeof(float)) {
    constexpr int partial_size = 16 * SIMD_SIZE;
    if (simd_gid != 0) {
      threadgroup float* dst =
          simd_gid == 3 ? red1 : red0 + (simd_gid - 1) * partial_size;
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          dst[(8 * h + i) * SIMD_SIZE + simd_lid] = C[h][i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int idx = (8 * h + i) * SIMD_SIZE + simd_lid;
          const U left = C[h][i] + red0[idx];
          const U right = red0[partial_size + idx] + red1[idx];
          const U acc = left + right;
          const int v = fm + (i / 4) * 8;
          const int r = row0 + 16 * h + fn + (i % 4);
          if (v < rows && r < N)
            y[v * N + r] = acc;
        }
      }
    }
    return;
  }

  // Sum the 4 simdgroups' partials (identical fragment layouts, so they line
  // up element by element): 1 -> 0 and 3 -> 2, then 2 -> 0.
  threadgroup float* red = (simd_gid & 2) ? red1 : red0;
  if (simd_gid & 1) {
#pragma unroll
    for (int h = 0; h < 2 * kHalves; h++) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        red[(8 * h + i) * SIMD_SIZE + simd_lid] = C[h][i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!(simd_gid & 1)) {
#pragma unroll
    for (int h = 0; h < 2 * kHalves; h++) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        C[h][i] += red[(8 * h + i) * SIMD_SIZE + simd_lid];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 2) {
#pragma unroll
    for (int h = 0; h < 2 * kHalves; h++) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        red0[(8 * h + i) * SIMD_SIZE + simd_lid] = C[h][i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    // C[2 * hh + c] holds rows 16 * hh + fm + (i / 4) * 8, weight rows
    // row0 + 16 * c + fn + i % 4.
#pragma unroll
    for (int h = 0; h < 2 * kHalves; h++) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int v = 16 * (h / 2) + fm + (i / 4) * 8;
        const int r = row0 + 16 * (h % 2) + fn + (i % 4);
        const U acc = C[h][i] + red0[(8 * h + i) * SIMD_SIZE + simd_lid];
        if (v < rows && r < N) {
          y[v * N + r] = acc;
        }
      }
    }
  }
}
#endif

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool aligned_N,
    bool batched, // unused
    int BM = 32,
    int BK = 32,
    int BN = 32,
    bool implied_bias = false,
    bool use_nax = false>
[[kernel]] void affine_qmm_t_splitk(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& k_partition_size [[buffer(8)]],
    const constant int& split_k_partition_stride [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  const int k_start = tid.z * k_partition_size;
  x += k_start;

  auto wl = (const device uint8_t*)w;
  wl += k_start * bytes_per_pack / pack_factor;
  scales += k_start / group_size;
  if (!implied_bias) {
    biases += k_start / group_size;
  }
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

#ifdef MLX_QMM_SPLITK_NAX
  // The host sets `use_nax` only when metal::is_nax_available() reports a
  // tensor unit; every other GPU takes the SIMD body below.
  constexpr bool kSplitkNax = use_nax;
  // PrismML's body is 2-bit gs128; nothing in it depends on either (4 values
  // a lane per 16-k step, whole groups a partition), so 4/8-bit and gs 32/64
  // take it too (numen-tech/gemma4-qat#315).
  constexpr bool kSplitkNaxWidth = (bits == 2 || bits == 4 || bits == 8) &&
      (group_size == 32 || group_size == 64 || group_size == 128);
  if constexpr (
      kSplitkNax && metal::is_same_v<T, float> && kSplitkNaxWidth && BM == 32 &&
      BN == 32) {
    static_assert(
        2 * 16 * SIMD_SIZE * sizeof(float) <= BM * BK_padded * sizeof(T),
        "splitk NAX reduction must fit in Xs / Ws");
    const int rows = min(M - int(tid.y) * BM, BM);
    const device T* xt = x + int(tid.y) * BM * static_cast<int64_t>(K);
    device float* yt = y + int(tid.y) * BM * static_cast<int64_t>(N);
    if (rows <= 16) {
      qmm_t_splitk_nax_impl<T, group_size, bits, 1, implied_bias>(
          (const device uint32_t*)wl,
          scales,
          biases,
          xt,
          yt,
          K,
          N,
          rows,
          k_partition_size,
          int(tid.x) * BN,
          simd_gid,
          simd_lid,
          (threadgroup float*)Xs,
          (threadgroup float*)Ws);
    } else {
      qmm_t_splitk_nax_impl<T, group_size, bits, 2, implied_bias>(
          (const device uint32_t*)wl,
          scales,
          biases,
          xt,
          yt,
          K,
          N,
          rows,
          k_partition_size,
          int(tid.x) * BN,
          simd_gid,
          simd_lid,
          (threadgroup float*)Xs,
          (threadgroup float*)Ws);
    }
    return;
  }
  // FP16 input takes the same body: its fragments and accumulators are FP32
  // (U), and the half activations, scales and offsets widen exactly on load,
  // so every product and sum is the one the FP32 body forms from those
  // values. The FP32 scratch of the cross-simdgroup reduction fits in the
  // half-typed Xs / Ws for one 16-row half; wider tiles keep the SIMD body.
  if constexpr (
      kSplitkNax && metal::is_same_v<T, half> && kSplitkNaxWidth && BM == 32 &&
      BN == 32) {
    static_assert(
        2 * 8 * SIMD_SIZE * sizeof(float) <= BM * BK_padded * sizeof(T),
        "splitk NAX half reduction must fit in Xs / Ws");
    const int rows = min(M - int(tid.y) * BM, BM);
    if (rows <= 16) {
      const device T* xt = x + int(tid.y) * BM * static_cast<int64_t>(K);
      device float* yt = y + int(tid.y) * BM * static_cast<int64_t>(N);
      qmm_t_splitk_nax_impl<T, group_size, bits, 1, implied_bias>(
          (const device uint32_t*)wl,
          scales,
          biases,
          xt,
          yt,
          K,
          N,
          rows,
          k_partition_size,
          int(tid.x) * BN,
          simd_gid,
          simd_lid,
          (threadgroup float*)Xs,
          (threadgroup float*)Ws);
      return;
    }
  }
#endif
  qmm_t_impl<T, group_size, bits, aligned_N, float, BM, BK, BN, implied_bias>(
      (const device uint32_t*)wl,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool aligned_N, // unused
    bool batched,
    int BM = 32,
    int BK = 32,
    int BN = 32,
    bool implied_bias = false,
    bool row_stride = false>
[[kernel]] void affine_qmm_n(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& x_batch_ndims [[buffer(8)]],
    const constant int* x_shape [[buffer(9)]],
    const constant int64_t* x_strides [[buffer(10)]],
    const constant int& w_batch_ndims [[buffer(11)]],
    const constant int* w_shape [[buffer(12)]],
    const constant int64_t* w_strides [[buffer(13)]],
    const constant int64_t* s_strides [[buffer(14)]],
    const constant int64_t* b_strides [[buffer(15)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  if (batched) {
    adjust_matrix_offsets<T>(
        x,
        w,
        scales,
        biases,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        b_strides,
        tid);
  }

  const QRowStrides rs = load_row_strides<row_stride>(
      w_batch_ndims, w_strides, s_strides, b_strides);
  qmm_n_impl<T, group_size, bits, BM, BK, BN, implied_bias, row_stride>(
      w,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      tid,
      lid,
      simd_gid,
      simd_lid,
      rs);
}

// The gather kernels with an implied-bias twin (numen-tech/gemma4-qat#1833):
// gather_qmv_fast, gather_qmv and the sorted gather_qmm_rhs, the routes a
// one-row-per-expert MoE layer takes. The host sends zero b_strides, so
// adjust_matrix_offsets leaves `biases` on the factor.
template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale = false,
    bool implied_bias = false>
[[kernel]] void affine_gather_qmv_fast(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmv_fast_impl<
      T,
      group_size,
      bits,
      /*partial_rows=*/false,
      /*bias_free=*/false,
      implied_bias>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale = false,
    bool implied_bias = false>
[[kernel]] void affine_gather_qmv(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmv_impl<T, group_size, bits, /*bias_free=*/false, implied_bias>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool has_global_scale = false>
[[kernel]] void affine_gather_qvm(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& in_vec_size [[buffer(7)]],
    const constant int& out_vec_size [[buffer(8)]],
    const constant int& x_batch_ndims [[buffer(9)]],
    const constant int* x_shape [[buffer(10)]],
    const constant int64_t* x_strides [[buffer(11)]],
    const constant int& w_batch_ndims [[buffer(12)]],
    const constant int* w_shape [[buffer(13)]],
    const constant int64_t* w_strides [[buffer(14)]],
    const constant int64_t* s_strides [[buffer(15)]],
    const constant int64_t* b_strides [[buffer(16)]],
    const constant int& batch_ndims [[buffer(17)]],
    const constant int* batch_shape [[buffer(18)]],
    const constant int64_t* lhs_strides [[buffer(19)]],
    const constant int64_t* rhs_strides [[buffer(20)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qvm_impl<T, group_size, bits>(
      w,
      scales,
      biases,
      x,
      y,
      in_vec_size,
      out_vec_size,
      in_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool aligned_N,
    bool batched, // unused
    int BM = 32,
    int BK = 32,
    int BN = 32>
[[kernel]] void affine_gather_qmm_t(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant int& M [[buffer(9)]],
    const constant int& x_batch_ndims [[buffer(10)]],
    const constant int* x_shape [[buffer(11)]],
    const constant int64_t* x_strides [[buffer(12)]],
    const constant int& w_batch_ndims [[buffer(13)]],
    const constant int* w_shape [[buffer(14)]],
    const constant int64_t* w_strides [[buffer(15)]],
    const constant int64_t* s_strides [[buffer(16)]],
    const constant int64_t* b_strides [[buffer(17)]],
    const constant int& batch_ndims [[buffer(18)]],
    const constant int* batch_shape [[buffer(19)]],
    const constant int64_t* lhs_strides [[buffer(20)]],
    const constant int64_t* rhs_strides [[buffer(21)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmm_t_impl<T, group_size, bits, aligned_N, T, BM, BK, BN>(
      w,
      scales,
      biases,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      K,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool aligned_N, // unused
    bool batched, // unused
    int BM = 32,
    int BK = 32,
    int BN = 32>
[[kernel]] void affine_gather_qmm_n(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device uint32_t* lhs_indices [[buffer(4)]],
    const device uint32_t* rhs_indices [[buffer(5)]],
    device T* y [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant int& M [[buffer(9)]],
    const constant int& x_batch_ndims [[buffer(10)]],
    const constant int* x_shape [[buffer(11)]],
    const constant int64_t* x_strides [[buffer(12)]],
    const constant int& w_batch_ndims [[buffer(13)]],
    const constant int* w_shape [[buffer(14)]],
    const constant int64_t* w_strides [[buffer(15)]],
    const constant int64_t* s_strides [[buffer(16)]],
    const constant int64_t* b_strides [[buffer(17)]],
    const constant int& batch_ndims [[buffer(18)]],
    const constant int* batch_shape [[buffer(19)]],
    const constant int64_t* lhs_strides [[buffer(20)]],
    const constant int64_t* rhs_strides [[buffer(21)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  adjust_matrix_offsets<T>(
      x,
      w,
      scales,
      biases,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      b_strides,
      tid);
  qmm_n_impl<T, group_size, bits, BM, BK, BN>(
      w, scales, biases, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unused
    bool transpose,
    int BM = 16,
    int BN = 32,
    int BK = 32,
    int WM = 1,
    int WN = 2,
    bool implied_bias = false>
[[kernel]] void affine_gather_qmm_rhs(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device T* scales [[buffer(2)]],
    const device T* biases [[buffer(3)]],
    const device int32_t* offsets [[buffer(4)]],
    device T* y [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    const constant int& num_groups [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      false,
      transpose,
      BK_padded,
      transpose ? BK_padded : BN_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      implied_bias>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[transpose ? BN * BK_padded : BK * BN_padded];

  // Compute the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int N_w = N * bytes_per_pack / pack_factor;
  const int N_g = N / group_size;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? N * K_w : K * N_w;
  const size_t stride_s = transpose ? N * K_g : K * N_g;
  int y_row;
  int group;
  short tgp_bm;
  if (!schedule_row_tile<BM>(
          offsets, num_groups, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
    return;
  }
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  // Prepare threadgroup bounds
  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  // Calculate the final tiles in the case that K is not aligned
  const int k_remain = K - K_it * BK;
  const short2 tile_x = short2(k_remain, tgp_bm);
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  // Move x and output to the correct block. An implied bias is one factor:
  // `biases` stays on it, for every column and every expert.
  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? y_col_long * K_g : y_col / group_size;
  if (!implied_bias) {
    biases += transpose ? y_col_long * K_g : y_col / group_size;
    biases += group * stride_s;
  }

  // Prepare threadgroup mma operation
  thread mma_t mma_op(simd_group_id, simd_lane_id);

  // Prepare threadgroup loading operations
  thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      biases,
      transpose ? K : N,
      Ws,
      simd_group_id,
      simd_lane_id);

  // Tile aligned so check outside of the hot loop
  if (tgp_bm == BM && (align_N || tgp_bn == BN)) {
    gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result(y, N);
  }

  // Tile partially aligned check rows
  else if (align_N || tgp_bn == BN) {
    gemm_loop_unaligned<false, true, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(BN, tgp_bm));
  }

  // Tile partially aligned check cols
  else if (tgp_bm == BM) {
    gemm_loop_unaligned<true, false, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(tgp_bn, BM));
  }

  // Nothing aligned so check both rows and cols
  else {
    gemm_loop_unaligned<false, false, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
    mma_op.store_result_safe(y, N, short2(tgp_bn, tgp_bm));
  }
}

template <typename T, int group_size, int bits, bool has_global_scale = false>
[[kernel]] void affine_quantize(
    const device T* w [[buffer(0)]],
    device uint8_t* out [[buffer(1)]],
    device T* scales [[buffer(2)]],
    device T* biases [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  constexpr float eps = 1e-7;
  constexpr int simd_size = 32;
  constexpr float n_bins = (1 << bits) - 1;
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int values_per_reduce = group_size / simd_size;
  constexpr int writes_per_reduce = pack_factor / values_per_reduce;
  constexpr int writes_per_pack =
      writes_per_reduce > 1 ? 1 : values_per_reduce / pack_factor;
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;

  static_assert(
      group_size % simd_size == 0,
      "Group size must be divisible by simd size.");

  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t in_index = offset * values_per_reduce;
  size_t out_index = power_of_2_bits
      ? offset * writes_per_pack
      : offset * bytes_per_pack / writes_per_reduce;

  float w_thread[values_per_reduce];
  float w_min = Limits<T>::max;
  float w_max = -Limits<T>::max;

#pragma clang loop unroll(full)
  for (int i = 0; i < values_per_reduce; i++) {
    float val = w[in_index + i];
    w_thread[i] = val;
    w_min = min(w_min, val);
    w_max = max(w_max, val);
  }

  w_min = simd_min(w_min);
  w_max = simd_max(w_max);

  float scale;
  float bias;

  if (bits == 1) {
    // Affine 1-bit: bit 0 -> w_min, bit 1 -> w_max
    scale = max(w_max - w_min, eps);
    bias = w_min;
  } else {
    scale = max((w_max - w_min) / n_bins, eps);
    bool side = abs(w_min) > abs(w_max);
    scale = side ? scale : -scale;
    float edge = side ? w_min : w_max;
    float q0 = round(edge / scale);
    bool at_zero = q0 == 0.0f;
    scale = at_zero ? scale : edge / q0;
    bias = at_zero ? 0 : edge;
  }

  // Write out the scales and biases
  size_t gindex = in_index / group_size;
  if (in_index % group_size == 0) {
    scales[gindex] = static_cast<T>(scale);
    biases[gindex] = static_cast<T>(bias);
  }

  using OutType = metal::conditional_t<bits == 5, uint64_t, uint32_t>;
  OutType output = 0;

#pragma clang loop unroll(full)
  for (int i = 0; i < values_per_reduce; i++) {
    uint8_t val = min(round((w_thread[i] - bias) / scale), n_bins);
    if (bits == 8) {
      output = val;
    } else {
      output |= val << (bits * (i % pack_factor));
    }

    if (pack_factor < values_per_reduce && i % pack_factor == pack_factor - 1) {
      out[out_index + i / pack_factor] = output;
      output = 0;
    } else {
#pragma clang loop unroll(full)
      for (int j = 1; j < writes_per_reduce; j++) {
        uint8_t sval = simd_shuffle_down(val, j);
        output |= static_cast<OutType>(sval)
            << (bits * (j * values_per_reduce + i));
      }
    }
  }
  if (bits == 3 || bits == 6) {
    if (in_index % pack_factor == 0 && out_index % bytes_per_pack == 0) {
      out[out_index] = output & 0xff;
      out[out_index + 1] = (output & 0xff00) >> 8;
      out[out_index + 2] = (output & 0xff0000) >> 16;
    }
  } else if (bits == 5) {
    if (in_index % pack_factor == 0 && out_index % bytes_per_pack == 0) {
      out[out_index] = output & 0xff;
      out[out_index + 1] = (output & 0xff00) >> 8;
      out[out_index + 2] = (output & 0xff0000) >> 16;
      out[out_index + 3] = (output & 0xff000000) >> 24;
      out[out_index + 4] = (output & 0xff00000000) >> 32;
    }
  } else {
    if (writes_per_reduce > 0 && out_index % writes_per_reduce == 0) {
      out[out_index / writes_per_reduce] = output;
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale = false,
    bool implied_bias = false>
[[kernel]] void affine_dequantize(
    const device uint8_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t oindex = offset * pack_factor;
  size_t gindex = oindex / group_size;
  T scale = scales[gindex];
  const T f = implied_bias ? biases[0] : T(0);
  T bias = affine_bias<T, T, bits, false, implied_bias>(
      scale, f, scale, biases + gindex);

  out += oindex;

  if (bits == 3) {
    w += offset * bytes_per_pack;
    out[0] = (w[0] & 0x7) * scale + bias;
    out[1] = ((w[0] & 0x38) >> 3) * scale + bias;
    out[2] = (((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * scale + bias;
    out[3] = ((w[1] & 0xe) >> 1) * scale + bias;
    out[4] = ((w[1] & 0x70) >> 4) * scale + bias;
    out[5] = (((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * scale + bias;
    out[6] = ((w[2] & 0x1c) >> 2) * scale + bias;
    out[7] = ((w[2] & 0xe0) >> 5) * scale + bias;
  } else if (bits == 5) {
    w += offset * bytes_per_pack;
    out[0] = (w[0] & 0x1f) * scale + bias;
    out[1] = (((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * scale + bias;
    out[2] = ((w[1] & 0x7c) >> 2) * scale + bias;
    out[3] = (((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * scale + bias;
    out[4] = (((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * scale + bias;
    out[5] = ((w[3] & 0x3e) >> 1) * scale + bias;
    out[6] = (((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * scale + bias;
    out[7] = ((w[4] & 0xf8) >> 3) * scale + bias;
  } else if (bits == 6) {
    w += offset * bytes_per_pack;
    out[0] = (w[0] & 0x3f) * scale + bias;
    out[1] = (((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * scale + bias;
    out[2] = (((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * scale + bias;
    out[3] = ((w[2] >> 2) & 0x3f) * scale + bias;
  } else {
    uint val = w[offset];
#pragma clang loop unroll(full)
    for (int i = 0; i < pack_factor; i++) {
      uint8_t d;
      if (bits == 1) {
        d = (val >> i) & 0x01;
      } else if (bits == 2) {
        d = (val >> (bits * i)) & 0x03;
      } else if (bits == 4) {
        d = (val >> (bits * i)) & 0x0f;
      } else if (bits == 8) {
        d = val;
      }
      out[i] = scale * d + bias;
    }
  }
}
