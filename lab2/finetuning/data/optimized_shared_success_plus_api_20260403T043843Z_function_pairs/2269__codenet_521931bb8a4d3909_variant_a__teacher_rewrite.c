/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2269
 * Dataset record id: teacher::codenet_521931bb8a4d3909_variant_a::grounded_direct_v1
 * sample_id: codenet_521931bb8a4d3909_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int propagate_strided_penalty(int *values, unsigned char *enabled, int n, int stride, int floor_value) {
    if (!values || !enabled || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        if (enabled[i] && values[i] > floor_value) {
            int step = i + 2;
            int penalty = values[i] / (i + 1);
            if (penalty < 1) {
                penalty = 1;
            }

            for (int j = i + step; j < n; j += step) {
                int next = values[j] - penalty;
                if (next > floor_value) {
                    values[j] = next;
                } else {
                    values[j] = floor_value;
                    enabled[j] = 0;
                }
            }
        }
    }

    int sum = 0;
    for (int k = 0; k < n; k += stride) {
        if (enabled[k]) {
            sum += values[k];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_strided_penalty(int *values, unsigned char *enabled, int n, int stride, int floor_value)
{
    if (!values || !enabled || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        if (enabled[i] && values[i] > floor_value) {
            int step = i + 2;
            int penalty = values[i] / (i + 1);
            if (penalty < 1) {
                penalty = 1;
            }

            int start = i + step;
            if (start < n) {
                int count = ((n - 1) - start) / step + 1;
                ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

                for (int t = 0; t < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(values + start + t * step, byte_stride, vl);
                    vint32m1_t vnext = __riscv_vsub_vx_i32m1(vs, penalty, vl);
                    vbool32_t keep_mask = __riscv_vmsgt_vx_i32m1_b32(vnext, floor_value, vl);
                    vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vnext, floor_value, keep_mask, vl);

                    __riscv_vsse32_v_i32m1(values + start + t * step, byte_stride, vout, vl);

                    vbool32_t disable_mask = __riscv_vmsle_vx_i32m1_b32(vnext, floor_value, vl);
                    vuint8mf4_t vzero8 = __riscv_vmv_v_x_u8mf4((uint8_t)0, vl);
                    __riscv_vsse8_v_u8mf4_m(disable_mask,
                                            enabled + start + t * step,
                                            (ptrdiff_t)step,
                                            vzero8,
                                            vl);
                    t += (int)vl;
                }
            }
        }
    }

    int sum = 0;
    for (int k = 0; k < n; k += stride) {
        if (enabled[k]) {
            sum += values[k];
        }
    }

    return sum;
}
