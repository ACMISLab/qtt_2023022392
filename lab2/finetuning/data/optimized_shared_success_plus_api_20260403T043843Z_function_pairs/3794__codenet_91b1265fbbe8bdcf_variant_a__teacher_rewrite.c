/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3794
 * Dataset record id: teacher::codenet_91b1265fbbe8bdcf_variant_a::grounded_direct_v1
 * sample_id: codenet_91b1265fbbe8bdcf_variant_a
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
long long build_conditional_path_scores(const int *data, int n, int stride, int *state, int state_len, int clamp) {
    if (!data || !state || n <= 0 || stride <= 0 || state_len <= 0) {
        return 0;
    }

    int max_value = clamp < 0 ? 0 : clamp;
    for (int j = 0; j < state_len; ++j) {
        state[j] = 0;
    }
    state[0] = 1;

    for (int i = 1; i < n; ++i) {
        int limit = i < state_len ? i : (state_len - 1);
        int sample = data[i * stride];
        for (int j = limit; j >= 1; --j) {
            int merged = state[j] + state[j - 1];
            if (((i + j) & 1) == 0) {
                merged += sample % 7;
            } else {
                merged -= sample % 5;
            }
            if (merged < 0) {
                merged = 0;
            } else if (merged > max_value) {
                merged = max_value;
            }
            state[j] = merged;
        }
    }

    long long total = 0;
    for (int j = 0; j < state_len; ++j) {
        int sample = data[(j % n) * stride];
        if (sample >= 0) {
            total += (long long)state[j] * (sample + 1);
        } else {
            total += state[j];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_conditional_path_scores(const int *data, int n, int stride, int *state, int state_len, int clamp)
{
    if (!data || !state || n <= 0 || stride <= 0 || state_len <= 0) {
        return 0;
    }

    int max_value = clamp < 0 ? 0 : clamp;

    for (int j = 0; j < state_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(state_len - j));
        __riscv_vse32_v_i32m1(state + j, __riscv_vmv_v_x_i32m1(0, vl), vl);
        j += (int)vl;
    }
    state[0] = 1;

    for (int i = 1; i < n; ++i) {
        int limit = (i < state_len) ? i : (state_len - 1);
        if (limit < 1) {
            continue;
        }

        int sample = data[i * stride];
        int add_even = sample % 7;
        int sub_odd = sample % 5;

        int j_hi = limit;
        while (j_hi >= 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)j_hi);
            int start = j_hi - (int)vl + 1;

            vint32m1_t vj = __riscv_vle32_v_i32m1(state + start, vl);
            vint32m1_t vjm1 = __riscv_vle32_v_i32m1(state + start - 1, vl);
            vint32m1_t vmerged = __riscv_vadd_vv_i32m1(vj, vjm1, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vjidx = __riscv_vadd_vx_u32m1(vid, (unsigned int)start, vl);
            vuint32m1_t vsum = __riscv_vadd_vx_u32m1(vjidx, (unsigned int)i, vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vsum, 1u, vl);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
            vbool32_t modd = __riscv_vmseq_vx_u32m1_b32(vpar, 1u, vl);

            vmerged = __riscv_vadd_vx_i32m1_m(meven, vmerged, add_even, vl);
            vmerged = __riscv_vsub_vx_i32m1_m(modd, vmerged, sub_odd, vl);

            vmerged = __riscv_vmax_vx_i32m1(vmerged, 0, vl);
            vmerged = __riscv_vmin_vx_i32m1(vmerged, max_value, vl);
            __riscv_vse32_v_i32m1(state + start, vmerged, vl);

            j_hi = start - 1;
        }
    }

    long long total = 0;
    for (int j = 0; j < state_len; ++j) {
        int sample = data[(j % n) * stride];
        if (sample >= 0) {
            total += (long long)state[j] * (long long)(sample + 1);
        } else {
            total += (long long)state[j];
        }
    }

    return total;
}
