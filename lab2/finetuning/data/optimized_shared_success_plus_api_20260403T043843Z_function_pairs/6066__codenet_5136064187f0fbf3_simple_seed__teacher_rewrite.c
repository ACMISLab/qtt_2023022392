/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6066
 * Dataset record id: teacher::codenet_5136064187f0fbf3_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5136064187f0fbf3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void make(int R, int C, const int *G, unsigned int *S) {
  for (int j = 0; j < C; ++j) {
    unsigned int bits = 0;
    for (int i = 0; i < R; ++i) {
      if (G[i * C + j]) {
        bits |= (1u << i);
      }
    }
    S[j] = bits;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void make(int R, int C, const int *G, unsigned int *S)
{
  if (C <= 0) {
    return;
  }

  for (int j = 0; j < C;) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
    vuint32m1_t vz = __riscv_vmv_v_x_u32m1(0, vl);
    __riscv_vse32_v_u32m1(S + j, vz, vl);
    j += (int)vl;
  }

  for (int i = 0; i < R; ++i) {
    const unsigned int bit = 1u << i;
    const int *row = G + (size_t)i * (size_t)C;

    for (int j = 0; j < C;) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
      vint32m1_t vg = __riscv_vle32_v_i32m1(row + j, vl);
      vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vg, 0, vl);

      vuint32m1_t vs = __riscv_vle32_v_u32m1(S + j, vl);
      vuint32m1_t vs_or = __riscv_vor_vx_u32m1(vs, bit, vl);
      vs = __riscv_vmerge_vvm_u32m1(vs, vs_or, m, vl);
      __riscv_vse32_v_u32m1(S + j, vs, vl);

      j += (int)vl;
    }
  }
}
