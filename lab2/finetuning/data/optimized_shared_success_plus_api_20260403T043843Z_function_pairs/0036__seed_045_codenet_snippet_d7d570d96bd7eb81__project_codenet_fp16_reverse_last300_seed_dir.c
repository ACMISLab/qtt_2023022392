/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0036
 * Dataset record id: seed_045_codenet_snippet_d7d570d96bd7eb81
 * sample_id: seed_045_codenet_snippet_d7d570d96bd7eb81
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
float seed_fn_045_codenet_snip(
    int n,
    const int *restrict t,
    const _Float16 *restrict sampled_v,
    int sampled_len
) {
    if (sampled_len <= 0) {
        return 0.0f;
    }
    float currentV = 0.0f;
    float sum = 0.0f;
    int currentT2 = 0;
    for (int i = 1; i <= n; i++) {
        int steps = t[i] * 2;
        for (int s = 0; s < steps; s++) {
            int idx = currentT2 + s + 1;
            if (idx >= sampled_len) {
                idx = sampled_len - 1;
            }
            float nextV = (float)sampled_v[idx];
            sum += 0.25f * (currentV + nextV);
            currentV = nextV;
        }
        currentT2 += steps;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_045_codenet_snip(
    int n,
    const int *restrict t,
    const _Float16 *restrict sampled_v,
    int sampled_len
) {
    if (sampled_len <= 0) {
        return 0.0f;
    }

    int total_steps = 0;
    for (int i = 1; i <= n; ++i) {
        total_steps += t[i] * 2;
    }
    if (total_steps <= 0) {
        return 0.0f;
    }

    const int last_idx = sampled_len - 1;
    int idxN = total_steps;
    if (idxN >= sampled_len) {
        idxN = last_idx;
    }
    const float vN = (float)sampled_v[idxN];

    const int interior = total_steps - 1;
    if (interior <= 0) {
        return 0.25f * vN;
    }

    int K = interior;
    if (K > last_idx) {
        K = last_idx;
    }

    float prefix_sum = 0.0f;
    if (K > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        const _Float16 *ptr = sampled_v + 1;
        size_t remaining = (size_t)K;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e16mf2(remaining);
            vfloat16mf2_t v16 = __riscv_vle16_v_f16mf2(ptr, vl);
            vfloat32m1_t v32 = __riscv_vfwcvt_f_f_v_f32m1(v16, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v32, vl);
            ptr += vl;
            remaining -= vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        prefix_sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    }

    float interior_sum = prefix_sum;
    const int repeat_count = interior - K;
    if (repeat_count > 0) {
        const float lastV = (float)sampled_v[last_idx];
        interior_sum += lastV * (float)repeat_count;
    }

    return 0.5f * interior_sum + 0.25f * vN;
}
