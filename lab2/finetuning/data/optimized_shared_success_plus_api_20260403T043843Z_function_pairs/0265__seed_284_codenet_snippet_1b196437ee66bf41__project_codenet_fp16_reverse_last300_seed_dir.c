/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0265
 * Dataset record id: seed_284_codenet_snippet_1b196437ee66bf41
 * sample_id: seed_284_codenet_snippet_1b196437ee66bf41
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
int seed_fn_284_codenet_snip(const _Float16 *restrict a, int n, int k, float x)
{
    int ans = 0;
    for (int i = 1; i <= n; ++i) {
        float v = (float)a[i] / x;
        ans += (int)v;
    }
    if (ans > k) {
        return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_284_codenet_snip(const _Float16 *restrict a, int n, int k, float x)
{
    long long tmp = 0;

    if (n > 0) {
        const _Float16 *p = a + 1;
        const size_t len = (size_t)n;
        const size_t vl = __riscv_vsetvl_e16m1(len);

        size_t i = 0;
        vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vl);

        for (; i + vl <= len; i += vl) {
            const vfloat16m1_t v_a16 = __riscv_vle16_v_f16m1(p + i, vl);
            const vfloat32m2_t v_a = __riscv_vfwcvt_f_f_v_f32m2(v_a16, vl);
            const vfloat32m2_t v_q = __riscv_vfdiv_vf_f32m2(v_a, x, vl);

            const vint64m4_t v_c = __riscv_vfwcvt_rtz_x_f_v_i64m4(v_q, vl);
            vacc = __riscv_vadd_vv_i64m4(vacc, v_c, vl);
        }

        const vint64m1_t v_sum =
            __riscv_vredsum_vs_i64m4_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vl), vl);
        tmp = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

        for (; i < len; ++i) {
            float v = (float)p[i] / x;
            tmp += (long long)(int)v;
        }
    }

    return tmp <= (long long)k;
}
