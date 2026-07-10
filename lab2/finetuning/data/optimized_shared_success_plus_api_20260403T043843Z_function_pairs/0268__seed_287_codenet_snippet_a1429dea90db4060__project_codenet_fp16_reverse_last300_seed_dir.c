/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0268
 * Dataset record id: seed_287_codenet_snippet_a1429dea90db4060
 * sample_id: seed_287_codenet_snippet_a1429dea90db4060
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
long long seed_fn_287_codenet_snip(const _Float16 *restrict p, long long a, float mid)
{
    long long ans = 0;
    if (mid == 0.0f) {
        for (long long i = 0; i < a; i++) {
            ans += (long long)((float)p[i] * 3.0f);
        }
    } else {
        for (long long i = 0; i < a; i++) {
            float m = (float)p[i] / mid;
            long long c = (long long)m;
            if ((float)c < m) {
                c++;
            }
            ans += c - 1;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_287_codenet_snip(const _Float16 *restrict p, long long a, float mid)
{
    long long ans = 0;

    if (a > 0) {
        const size_t len = (size_t)a;
        const size_t vl = __riscv_vsetvl_e16m1(len);

        size_t i = 0;
        vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vl);

        if (mid == 0.0f) {
            for (; i + vl <= len; i += vl) {
                const vfloat16m1_t v_p16 = __riscv_vle16_v_f16m1(p + i, vl);
                const vfloat32m2_t v_p32 = __riscv_vfwcvt_f_f_v_f32m2(v_p16, vl);
                const vfloat32m2_t v_m = __riscv_vfmul_vf_f32m2(v_p32, 3.0f, vl);

                const vint64m4_t v_c = __riscv_vfwcvt_rtz_x_f_v_i64m4(v_m, vl);
                vacc = __riscv_vadd_vv_i64m4(vacc, v_c, vl);
            }

            const vint64m1_t v_sum =
                __riscv_vredsum_vs_i64m4_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vl), vl);
            ans = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

            for (; i < len; ++i) {
                ans += (long long)((float)p[i] * 3.0f);
            }
        } else {
            for (; i + vl <= len; i += vl) {
                const vfloat16m1_t v_p16 = __riscv_vle16_v_f16m1(p + i, vl);
                const vfloat32m2_t v_p32 = __riscv_vfwcvt_f_f_v_f32m2(v_p16, vl);
                const vfloat32m2_t v_q = __riscv_vfdiv_vf_f32m2(v_p32, mid, vl);

                vint64m4_t v_c = __riscv_vfwcvt_rtz_x_f_v_i64m4(v_q, vl);
                const vfloat32m2_t v_cf = __riscv_vfncvt_f_x_w_f32m2(v_c, vl);
                const vbool16_t m_inc = __riscv_vmflt_vv_f32m2_b16(v_cf, v_q, vl);
                v_c = __riscv_vadd_vx_i64m4_m(m_inc, v_c, 1, vl);

                v_c = __riscv_vsub_vx_i64m4(v_c, 1, vl);
                vacc = __riscv_vadd_vv_i64m4(vacc, v_c, vl);
            }

            const vint64m1_t v_sum =
                __riscv_vredsum_vs_i64m4_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vl), vl);
            ans = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

            for (; i < len; ++i) {
                float m = (float)p[i] / mid;
                long long c = (long long)m;
                if ((float)c < m) {
                    c++;
                }
                ans += c - 1;
            }
        }
    }

    return ans;
}
