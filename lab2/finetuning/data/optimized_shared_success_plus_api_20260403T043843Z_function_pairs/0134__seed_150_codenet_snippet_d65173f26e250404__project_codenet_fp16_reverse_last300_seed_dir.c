/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0134
 * Dataset record id: seed_150_codenet_snippet_d65173f26e250404
 * sample_id: seed_150_codenet_snippet_d65173f26e250404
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
float seed_fn_150_codenet_snip(int n, const _Float16 *restrict a) {
    float even = 1.0f;
    float odd = 0.0f;
    for (int i = 0; i < n; ++i) {
        float pi = (float)a[i];
        float next_even = even * (1.0f - pi) + odd * pi;
        float next_odd = odd * (1.0f - pi) + even * pi;
        even = next_even;
        odd = next_odd;
    }
    return even;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_150_codenet_snip(int n, const _Float16 *restrict a) {
    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t v_prod = __riscv_vfmv_v_f_f32m2(1.0f, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));
        const vfloat16m1_t v_p_h = __riscv_vle16_v_f16m1(&a[i], vl);
        vl = __riscv_vsetvl_e32m2(vl);

        const vfloat32m2_t v_p = __riscv_vfwcvt_f_f_v_f32m2(v_p_h, vl);
        const vfloat32m2_t v_two_p = __riscv_vfmul_vf_f32m2(v_p, 2.0f, vl);
        const vfloat32m2_t v_one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
        const vfloat32m2_t v_term = __riscv_vfsub_vv_f32m2(v_one, v_two_p, vl);
        v_prod = __riscv_vfmul_vv_f32m2(v_prod, v_term, vl);
        i += (int)vl;
    }

    vlmax = __riscv_vsetvlmax_e32m2();
    for (size_t offset = vlmax / 2; offset > 0; offset >>= 1) {
        const vfloat32m2_t v_shift = __riscv_vslidedown_vx_f32m2(v_prod, offset, vlmax);
        v_prod = __riscv_vfmul_vv_f32m2(v_prod, v_shift, vlmax);
    }

    const float d = __riscv_vfmv_f_s_f32m2_f32(v_prod);
    return 0.5f * (1.0f + d);
}
