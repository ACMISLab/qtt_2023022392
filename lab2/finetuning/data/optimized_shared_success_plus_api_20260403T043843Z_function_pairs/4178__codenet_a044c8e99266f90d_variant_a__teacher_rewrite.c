/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4178
 * Dataset record id: teacher::codenet_a044c8e99266f90d_variant_a::grounded_direct_v1
 * sample_id: codenet_a044c8e99266f90d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reduce_packed_lower_triangle(const int *packed, int rows, int bias, int clamp, int *row_sums) {
    int offset = 0;
    int total = 0;

    for (int i = 0; i < rows; ++i) {
        int row_sum = 0;
        for (int j = 0; j <= i; ++j) {
            int v = packed[offset + j] + bias;
            if (v > clamp) {
                v = clamp;
            } else if (v < -clamp) {
                v = -clamp;
            }

            if (((i + j) & 1) == 0) {
                row_sum += v;
            } else {
                row_sum -= v;
            }
        }

        row_sums[i] = row_sum;
        total += row_sum;
        offset += i + 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_packed_lower_triangle(const int *packed, int rows, int bias, int clamp, int *row_sums)
{
    int offset = 0;
    int total = 0;

    for (int i = 0; i < rows; ++i) {
        int len = i + 1;
        int j = 0;
        int32_t clamp_hi = (int32_t)clamp;
        int32_t clamp_lo = (int32_t)-clamp;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (j < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(packed + offset + j), vl);
            v = __riscv_vadd_vx_i32m1(v, (int32_t)bias, vl);
            v = __riscv_vmin_vx_i32m1(v, clamp_hi, vl);
            v = __riscv_vmax_vx_i32m1(v, clamp_lo, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(vid, 1u, vl);
            if (((i + j) & 1) != 0) {
                parity = __riscv_vxor_vx_u32m1(parity, 1u, vl);
            }
            vint32m1_t vsign = __riscv_vreinterpret_v_u32m1_i32m1(parity);
            vsign = __riscv_vmul_vx_i32m1(vsign, -2, vl);
            vsign = __riscv_vadd_vx_i32m1(vsign, 1, vl);
            v = __riscv_vmul_vv_i32m1(v, vsign, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int row_sum = __riscv_vmv_x_s_i32m1_i32(vred);

        row_sums[i] = row_sum;
        total += row_sum;
        offset += len;
    }

    return total;
}
