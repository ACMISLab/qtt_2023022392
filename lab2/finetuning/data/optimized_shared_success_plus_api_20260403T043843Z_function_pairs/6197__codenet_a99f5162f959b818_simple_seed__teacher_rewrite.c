/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6197
 * Dataset record id: teacher::codenet_a99f5162f959b818_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a99f5162f959b818_simple_seed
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
void dp(int a, int b, const int *stop, int *area) {
    int stride = b + 1;
    for (int i = 1; i <= b; ++i) {
        for (int j = 1; j <= a; ++j) {
            int idx = j * stride + i;
            if ((i == 1 && j == 1) || stop[idx] == 1) {
                continue;
            }
            area[idx] = area[(j - 1) * stride + i] + area[j * stride + (i - 1)];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dp(int a, int b, const int *stop, int *area)
{
    int stride = b + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 1; i <= b; ++i) {
        int prev = area[i];
        int j = 1;

        if (i == 1 && a >= 1) {
            int oldv = area[stride + 1];
            prev = oldv;
            j = 2;
        }

        while (j <= a) {
            int stopv = stop[(ptrdiff_t)j * (ptrdiff_t)stride + i];
            if (stopv == 1) {
                prev = area[(ptrdiff_t)j * (ptrdiff_t)stride + i];
                ++j;
                continue;
            }

            int run_end = j;
            while (run_end <= a && stop[(ptrdiff_t)run_end * (ptrdiff_t)stride + i] != 1) {
                ++run_end;
            }

            int pos = j;
            while (pos < run_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run_end - pos));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                const int32_t *left_base = (const int32_t *)(area + (ptrdiff_t)pos * (ptrdiff_t)stride + (i - 1));
                vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_base, byte_stride, vl);

                vint32m1_t vps = vleft;
                for (size_t off = 1; off < vl; off <<= 1) {
                    vint32m1_t vsh = __riscv_vslideup_vx_i32m1(vzero, vps, off, vl);
                    vps = __riscv_vadd_vv_i32m1(vps, vsh, vl);
                }

                vint32m1_t vout = __riscv_vadd_vx_i32m1(vps, prev, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(area + (ptrdiff_t)pos * (ptrdiff_t)stride + i), byte_stride, vout, vl);

                vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, (size_t)(vl - 1), vl);
                prev = __riscv_vmv_x_s_i32m1_i32(vlast);
                pos += (int)vl;
            }

            j = run_end;
        }
    }
}
