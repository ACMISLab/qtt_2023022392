/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0261
 * Dataset record id: seed_280_codenet_snippet_76dfb03f0c378dd4
 * sample_id: seed_280_codenet_snippet_76dfb03f0c378dd4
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
int seed_fn_280_codenet_snip(const _Float16 *restrict A, int N, long long K, int output)
{
    long long tmp = 0;
    for (int i = 0; i < N; ++i) {
        float x = (float)A[i];
        float q = x / (float)output;
        long long c = (long long)q;
        if ((float)c < q) {
            c += 1;
        }
        tmp += c;
    }
    return tmp - (long long)N <= K;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_280_codenet_snip(const _Float16 *restrict A, int N, long long K, int output)
{
    long long tmp = 0;

    if (N > 0) {
        const float out_f = (float)output;
        const size_t n = (size_t)N;
        const size_t vl = __riscv_vsetvl_e16m1(n);

        size_t i = 0;
        vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vl);

        for (; i + vl <= n; i += vl) {
            const vfloat16m1_t v_a16 = __riscv_vle16_v_f16m1(A + i, vl);
            const vfloat32m2_t v_a = __riscv_vfwcvt_f_f_v_f32m2(v_a16, vl);
            const vfloat32m2_t v_q = __riscv_vfdiv_vf_f32m2(v_a, out_f, vl);

            vint64m4_t v_c = __riscv_vfwcvt_rtz_x_f_v_i64m4(v_q, vl);
            const vfloat32m2_t v_cf = __riscv_vfncvt_f_x_w_f32m2(v_c, vl);
            const vbool16_t m_inc = __riscv_vmflt_vv_f32m2_b16(v_cf, v_q, vl);
            v_c = __riscv_vadd_vx_i64m4_m(m_inc, v_c, 1, vl);

            vacc = __riscv_vadd_vv_i64m4(vacc, v_c, vl);
        }

        const vint64m1_t v_sum =
            __riscv_vredsum_vs_i64m4_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vl), vl);
        tmp = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

        for (; i < n; ++i) {
            float x = (float)A[i];
            float q = x / out_f;
            long long c = (long long)q;
            if ((float)c < q) {
                c += 1;
            }
            tmp += c;
        }
    }

    return (tmp - (long long)N) <= K;
}
