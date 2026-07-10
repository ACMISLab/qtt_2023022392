/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6249
 * Dataset record id: teacher::codenet_c87bf929b71bb100_variant_a::whitelist_strict_v1
 * sample_id: codenet_c87bf929b71bb100_variant_a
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
int max_strided_gain(const int *arr, int n, int stride, int damp) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int best = arr[0] - damp;
    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int running = 0;
        for (int idx = offset; idx < n; idx += stride) {
            int value = *(arr + idx);
            if (value >= 0) {
                running += value - damp;
            } else {
                running += value + damp;
            }

            if (running > best) {
                best = running;
            }
            if (running < 0) {
                running = 0;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_strided_gain(const int *arr, int n, int stride, int damp)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int best = arr[0] - damp;
    const int max_offset = (stride < n) ? stride : n;

    for (int offset_base = 0; offset_base < max_offset; ) {
        const size_t vl_offsets = __riscv_vsetvl_e32m1((size_t)(max_offset - offset_base));
        size_t vl = vl_offsets;

        vint32m1_t vrunning = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(INT32_MIN, vl);

        for (int k = 0; ; ++k) {
            const ptrdiff_t base_idx = (ptrdiff_t)k * (ptrdiff_t)stride + (ptrdiff_t)offset_base;
            if (base_idx >= (ptrdiff_t)n) {
                break;
            }

            size_t valid = (size_t)((ptrdiff_t)n - base_idx);
            if (valid < vl) {
                vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INT32_MIN, vl);
                vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vl);
                int chunk_max = __riscv_vmv_x_s_i32m1_i32(vred);
                if (chunk_max > best) {
                    best = chunk_max;
                }

                if (valid == 0) {
                    vl = 0;
                    break;
                }
                vl = __riscv_vsetvl_e32m1(valid);
            }

            const int32_t *base = (const int32_t *)(arr + base_idx);
            vint32m1_t vs = __riscv_vle32_v_i32m1(base, vl);

            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
            vint32m1_t gain_pos = __riscv_vsub_vx_i32m1(vs, damp, vl);
            vint32m1_t gain_neg = __riscv_vadd_vx_i32m1(vs, damp, vl);
            vint32m1_t gain = __riscv_vmerge_vvm_i32m1(gain_pos, gain_neg, neg, vl);

            vrunning = __riscv_vadd_vv_i32m1(vrunning, gain, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, vrunning, vl);
            vrunning = __riscv_vmax_vx_i32m1(vrunning, 0, vl);
        }

        if (vl > 0) {
            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INT32_MIN, vl);
            vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vl);
            int chunk_max = __riscv_vmv_x_s_i32m1_i32(vred);
            if (chunk_max > best) {
                best = chunk_max;
            }
        }

        offset_base += (int)vl_offsets;
    }

    return best;
}
