/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0183
 * Dataset record id: seed_201_codenet_snippet_af512173a3dce38e
 * sample_id: seed_201_codenet_snippet_af512173a3dce38e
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
void seed_fn_201_codenet_snip(float *restrict ans, const _Float16 *restrict a, int n, _Float16 x) {
    if (n <= 0) {
        return;
    }
    ans[0] = 0.5f * (float)x;
    for (int i = 0; i < n - 1; i++) {
        float ai = (float)a[i];
        ans[i + 1] = ai - ans[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_201_codenet_snip(float *restrict ans, const _Float16 *restrict a, int n, _Float16 x) {
    if (n <= 0) {
        return;
    }
    const float ans0 = 0.5f * (float)x;
    ans[0] = ans0;
    if (n == 1) {
        return;
    }

    if (n == 2) {
        ans[1] = (float)a[0] - ans0;
        return;
    }

    const size_t pair_count = (size_t)(n - 1) / 2;
    float carry = ans0;

    const ptrdiff_t stride_h = (ptrdiff_t)(2 * sizeof(_Float16));
    const ptrdiff_t stride_f = (ptrdiff_t)(2 * sizeof(float));

    size_t t = 0;
    while (t < pair_count) {
        const size_t vl = __riscv_vsetvl_e16m1(pair_count - t);

        const _Float16 *base_even = a + (2 * t);
        const _Float16 *base_odd = base_even + 1;

        const vfloat16m1_t even_h = __riscv_vlse16_v_f16m1(base_even, stride_h, vl);
        const vfloat16m1_t odd_h = __riscv_vlse16_v_f16m1(base_odd, stride_h, vl);

        const vfloat32m2_t even = __riscv_vfwcvt_f_f_v_f32m2(even_h, vl);
        const vfloat32m2_t odd = __riscv_vfwcvt_f_f_v_f32m2(odd_h, vl);
        const vfloat32m2_t delta = __riscv_vfsub_vv_f32m2(odd, even, vl);

        vfloat32m2_t scan = delta;
        const vfloat32m2_t vzero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            const vfloat32m2_t shifted = __riscv_vslideup_vx_f32m2(vzero, scan, off, vl);
            scan = __riscv_vfadd_vv_f32m2(scan, shifted, vl);
        }

        const vfloat32m2_t ex = __riscv_vfslide1up_vf_f32m2(scan, 0.0f, vl);
        const vfloat32m2_t carry_vec = __riscv_vfmv_v_f_f32m2(carry, vl);
        const vfloat32m2_t e_vec = __riscv_vfadd_vv_f32m2(carry_vec, ex, vl);
        const vfloat32m2_t o_vec = __riscv_vfsub_vv_f32m2(even, e_vec, vl);

        float *out_even = ans + (2 * t);
        float *out_odd = out_even + 1;
        __riscv_vsse32_v_f32m2(out_even, stride_f, e_vec, vl);
        __riscv_vsse32_v_f32m2(out_odd, stride_f, o_vec, vl);

        const vfloat32m2_t last_v = __riscv_vslidedown_vx_f32m2(scan, vl - 1, vl);
        carry += __riscv_vfmv_f_s_f32m2_f32(last_v);
        t += vl;
    }

    ans[2 * pair_count] = carry;
    if ((n & 1) == 0) {
        ans[n - 1] = (float)a[n - 2] - carry;
    }
}
