/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0038
 * Dataset record id: seed_047_codenet_snippet_df75fb09a88c28df
 * sample_id: seed_047_codenet_snippet_df75fb09a88c28df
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
float seed_fn_047_codenet_snip(
    int T,
    float *restrict ub,
    const _Float16 *restrict ub_in
) {
    int limit = 2 * T;
    for (int x = 0; x <= limit; x++) {
        float candidate = (float)ub_in[x];
        if (ub[x] > candidate) {
            ub[x] = candidate;
        }
    }
    ub[0] = 0.0f;
    ub[limit] = 0.0f;
    for (int x = 0; x < limit; x++) {
        float cand = ub[x] + 1.0f;
        if (ub[x + 1] > cand) {
            ub[x + 1] = cand;
        }
    }
    for (int x = limit; x > 0; x--) {
        float cand = ub[x] + 1.0f;
        if (ub[x - 1] > cand) {
            ub[x - 1] = cand;
        }
    }
    float ans = 0.0f;
    for (int x = 0; x < limit; x++) {
        ans += (ub[x] + ub[x + 1]) * 0.5f;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_047_codenet_snip(
    int T,
    float *restrict ub,
    const _Float16 *restrict ub_in
) {
    int limit = 2 * T;

    int init_count = limit + 1;
    if (init_count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)init_count);
        int x = 0;
        while (x < init_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(init_count - x));
            vfloat32m1_t vub = __riscv_vle32_v_f32m1(&ub[x], vl);
            vfloat16mf2_t vin_h = __riscv_vle16_v_f16mf2(&ub_in[x], vl);
            vfloat32m1_t vcand = __riscv_vfwcvt_f_f_v_f32m1(vin_h, vl);
            __riscv_vse32_v_f32m1(&ub[x], __riscv_vfmin_vv_f32m1(vub, vcand, vl), vl);
            x += (int)vl;
        }
    }

    ub[0] = 0.0f;
    ub[limit] = 0.0f;

    for (int x = 0; x < limit; x++) {
        float cand = ub[x] + 1.0f;
        if (ub[x + 1] > cand) {
            ub[x + 1] = cand;
        }
    }
    for (int x = limit; x > 0; x--) {
        float cand = ub[x] + 1.0f;
        if (ub[x - 1] > cand) {
            ub[x - 1] = cand;
        }
    }

    float ans = 0.0f;
    int sum_count = limit;
    if (sum_count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)sum_count);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int x = 0;
        while (x < sum_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(sum_count - x));
            vfloat32m1_t va = __riscv_vle32_v_f32m1(&ub[x], vl);
            vfloat32m1_t vb = __riscv_vle32_v_f32m1(&ub[x + 1], vl);
            vfloat32m1_t vpair = __riscv_vfadd_vv_f32m1(va, vb, vl);
            vpair = __riscv_vfmul_vf_f32m1(vpair, 0.5f, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, vpair, vl);
            x += (int)vl;
        }

        vfloat32m1_t vred =
            __riscv_vfredusum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
        ans = __riscv_vfmv_f_s_f32m1_f32(vred);
    }
    return ans;
}
