/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0246
 * Dataset record id: seed_265_codenet_snippet_b91644968f337c4c
 * sample_id: seed_265_codenet_snippet_b91644968f337c4c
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
float seed_fn_265_codenet_snip(const _Float16 *restrict xs, int K) {
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        float x = (float)xs[i];
        float e = (x + 1.0f) * 0.5f;
        sum += e;
    }
    float ans = sum;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_265_codenet_snip(const _Float16 *restrict xs, int K)
{
    if (K <= 0) return 0.0f;

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)K);
    vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

    int i = 0;
    while (i < K) {
        size_t vl = __riscv_vsetvl_e16m2((size_t)(K - i));
        vfloat16m2_t v16 = __riscv_vle16_v_f16m2(xs + i, vl);
        vfloat32m4_t v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
        vl = __riscv_vsetvl_e32m4(vl);
        vsum = __riscv_vfadd_vv_f32m4(vsum, v32, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(1);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    size_t vlred = __riscv_vsetvl_e32m4(vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m4_f32m1(vsum, vzero, vlred);
    float sum_x = __riscv_vfmv_f_s_f32m1_f32(vres);

    return sum_x * 0.5f + 0.5f * (float)K;
}
