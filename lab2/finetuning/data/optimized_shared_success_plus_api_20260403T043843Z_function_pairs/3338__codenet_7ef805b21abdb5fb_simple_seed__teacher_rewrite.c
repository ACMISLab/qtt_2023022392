/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3338
 * Dataset record id: teacher::codenet_7ef805b21abdb5fb_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ef805b21abdb5fb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void otosu(long long h, int *restrict tbl) {
  for (int x = 0; x < 5; ++x) {
    for (long long y = h - 1; y >= 0; --y) {
      long long dst = y * 5 + x;
      if (tbl[dst] == 0) {
        long long src = -1;
        for (long long y2 = y - 1; y2 >= 0; --y2) {
          long long idx = y2 * 5 + x;
          if (src < 0 && tbl[idx] != 0) {
            src = y2;
          }
        }
        if (src >= 0) {
          long long src_idx = src * 5 + x;
          int t = tbl[dst];
          tbl[dst] = tbl[src_idx];
          tbl[src_idx] = t;
        }
      }
    }
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void otosu(long long h, int *restrict tbl)
{
    if (h <= 0) {
        return;
    }

    const ptrdiff_t stride = (ptrdiff_t)(5 * (int)sizeof(int32_t));

    for (int x = 0; x < 5; ++x) {
        long long write_y = h - 1;

        for (long long y = h - 1; y >= 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y + 1));
            const int32_t *src = (const int32_t *)(tbl + y * 5 + x);
            vint32m1_t v = __riscv_vlse32_v_i32m1(src, -stride, vl);

            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(nz, vl);
            if (cnt != 0) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
                size_t vls = __riscv_vsetvl_e32m1(cnt);
                int32_t *dst = (int32_t *)(tbl + write_y * 5 + x);
                __riscv_vsse32_v_i32m1(dst, -stride, packed, vls);
                write_y -= (long long)cnt;
            }
            y -= (long long)vl;
        }

        for (long long y = write_y; y >= 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y + 1));
            int32_t *dst = (int32_t *)(tbl + y * 5 + x);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(dst, -stride, vz, vl);
            y -= (long long)vl;
        }
    }
}
