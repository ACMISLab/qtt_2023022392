/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0271
 * Dataset record id: seed_290_codenet_snippet_1aa34ffe1e62ab7a
 * sample_id: seed_290_codenet_snippet_1aa34ffe1e62ab7a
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
float seed_fn_290_codenet_snip(const _Float16 *restrict digits, int n, int has_dot, int sign, float integer_part)
{
    float x = integer_part;
    if (has_dot) {
        float tmp = 1.0f;
        for (int i = 0; i < n; i++) {
            float d = (float)digits[i];
            tmp /= 10.0f;
            x += tmp * d;
        }
    }
    if (sign) {
        x = -x;
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_290_codenet_snip(const _Float16 *restrict digits, int n, int has_dot, int sign,
                               float integer_part)
{
    float x = integer_part;

    if (has_dot && n > 0) {
        size_t len = (size_t)n;
        size_t vl = __riscv_vsetvl_e16m1(len);
        size_t n_vec = (len / vl) * vl;

        float pow10[vl];
        float tmp = 1.0f;
        for (size_t k = 0; k < vl; ++k) {
            tmp /= 10.0f;
            pow10[k] = tmp;
        }

        vfloat32m2_t vpow = __riscv_vle32_v_f32m2(pow10, vl);
        vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vl);

        float base = 1.0f;
        size_t i = 0;
        for (; i < n_vec; i += vl) {
            vfloat16m1_t vd16 = __riscv_vle16_v_f16m1(digits + i, vl);
            vfloat32m2_t vd32 = __riscv_vfwcvt_f_f_v_f32m2(vd16, vl);
            vfloat32m2_t vwt = __riscv_vfmul_vf_f32m2(vpow, base, vl);
            vfloat32m2_t vprod = __riscv_vfmul_vv_f32m2(vd32, vwt, vl);
            vacc = __riscv_vfadd_vv_f32m2(vacc, vprod, vl);
            base *= pow10[vl - 1];
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vsumv = __riscv_vfredusum_vs_f32m2_f32m1(vacc, vzero, vl);
        x += __riscv_vfmv_f_s_f32m1_f32(vsumv);

        float tmp_tail = base;
        for (; i < len; ++i) {
            float d = (float)digits[i];
            tmp_tail /= 10.0f;
            x += tmp_tail * d;
        }
    }

    if (sign) {
        x = -x;
    }

    return x;
}
