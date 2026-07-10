/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3565
 * Dataset record id: teacher::codenet_889e926318cee8ba_variant_a::grounded_direct_v1
 * sample_id: codenet_889e926318cee8ba_variant_a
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
int refine_stride_candidates(const int *values, int n, int stride, int target_updates, int candidates[2], int *gain_sum)
{
    if (!values || !candidates || !gain_sum || n <= 0 || stride <= 0 || target_updates <= 0) {
        return 0;
    }

    int updates = 0;
    int gain = 0;

    for (int d = 0; d < n; d += stride) {
        int v = *(values + d);
        int chosen_slot = -1;
        int chosen_gain = 0;

        for (int i = 0; i < 2; ++i) {
            int current = *(candidates + i);
            if (v > current) {
                int delta = v - current;
                if (delta > chosen_gain) {
                    chosen_gain = delta;
                    chosen_slot = i;
                }
            }
        }

        if (chosen_slot >= 0) {
            candidates[chosen_slot] = v;
            gain += chosen_gain;
            ++updates;
            if (updates >= target_updates) {
                break;
            }
        }
    }

    *gain_sum = gain;
    return updates >= target_updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_stride_candidates(const int *values, int n, int stride, int target_updates, int candidates[2], int *gain_sum)
{
    if (!values || !candidates || !gain_sum || n <= 0 || stride <= 0 || target_updates <= 0) {
        return 0;
    }

    int updates = 0;
    int gain = 0;
    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int idx = 0;
    while (idx < count && updates < target_updates) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int *base = values + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        int c0 = candidates[0];
        int c1 = candidates[1];
        vbool32_t m0 = __riscv_vmsgt_vx_i32m1_b32(vv, c0, vl);
        vbool32_t m1 = __riscv_vmsgt_vx_i32m1_b32(vv, c1, vl);
        vbool32_t m = __riscv_vmor_mm_b32(m0, m1, vl);

        long first = __riscv_vfirst_m_b32(m, vl);
        if (first < 0) {
            idx += (int)vl;
            continue;
        }

        int pos = idx + (int)first;
        int v = values[(ptrdiff_t)pos * (ptrdiff_t)stride];

        int chosen_slot = -1;
        int chosen_gain = 0;
        for (int i = 0; i < 2; ++i) {
            int current = candidates[i];
            if (v > current) {
                int delta = v - current;
                if (delta > chosen_gain) {
                    chosen_gain = delta;
                    chosen_slot = i;
                }
            }
        }

        if (chosen_slot >= 0) {
            candidates[chosen_slot] = v;
            gain += chosen_gain;
            ++updates;
        }

        idx = pos + 1;
    }

    *gain_sum = gain;
    return updates >= target_updates;
}
