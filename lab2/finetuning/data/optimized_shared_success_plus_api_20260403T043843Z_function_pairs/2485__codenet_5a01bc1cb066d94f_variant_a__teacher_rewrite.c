/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2485
 * Dataset record id: teacher::codenet_5a01bc1cb066d94f_variant_a::grounded_direct_v1
 * sample_id: codenet_5a01bc1cb066d94f_variant_a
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
int min_strided_transition_cost(const int *samples, int length, int stride, int jump_penalty, int *dp) {
    if (samples == 0 || dp == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    dp[0] = samples[0];

    for (int i = 1; i < length; ++i) {
        int curr = samples[i * stride];
        int prev = samples[(i - 1) * stride];
        int diff1 = curr - prev;
        if (diff1 < 0) {
            diff1 = -diff1;
        }

        int best = dp[i - 1] + diff1;

        if (i > 1) {
            int prev2 = samples[(i - 2) * stride];
            int diff2 = curr - prev2;
            if (diff2 < 0) {
                diff2 = -diff2;
            }

            int alt = dp[i - 2] + diff2 + jump_penalty;
            if (alt < best) {
                best = alt;
            }
        }

        if (curr < 0) {
            int reset_cost = -curr;
            if (reset_cost < best) {
                best = reset_cost;
            }
        }

        dp[i] = best;
    }

    int min_cost = dp[0];
    for (int i = 1; i < length; ++i) {
        if (dp[i] < min_cost) {
            min_cost = dp[i];
        }
    }

    return min_cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_strided_transition_cost(const int *samples, int length, int stride, int jump_penalty, int *dp)
{
    if (samples == 0 || dp == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int gathered[length];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(samples + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(gathered + i, vs, vl);
        i += (int)vl;
    }

    dp[0] = gathered[0];

    for (int i = 1; i < length; ++i) {
        int curr = gathered[i];
        int prev = gathered[i - 1];
        int diff1 = curr - prev;
        if (diff1 < 0) {
            diff1 = -diff1;
        }

        int best = dp[i - 1] + diff1;

        if (i > 1) {
            int prev2 = gathered[i - 2];
            int diff2 = curr - prev2;
            if (diff2 < 0) {
                diff2 = -diff2;
            }

            int alt = dp[i - 2] + diff2 + jump_penalty;
            if (alt < best) {
                best = alt;
            }
        }

        if (curr < 0) {
            int reset_cost = -curr;
            if (reset_cost < best) {
                best = reset_cost;
            }
        }

        dp[i] = best;
    }

    const int32_t inf = (int32_t)0x7fffffff;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(inf, vlmax);
    for (size_t i = 0; i < (size_t)length; i += vlmax) {
        size_t remaining = (size_t)length - i;
        vbool32_t m_active =
            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t vdp =
            __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)dp + i, vlmax);
        vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);
        vdp = __riscv_vmerge_vxm_i32m1(vdp, inf, m_inactive, vlmax);

        vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vdp, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(inf, 1);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
