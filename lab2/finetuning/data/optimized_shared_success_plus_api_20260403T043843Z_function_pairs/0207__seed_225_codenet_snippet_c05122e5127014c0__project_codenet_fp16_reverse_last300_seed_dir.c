/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0207
 * Dataset record id: seed_225_codenet_snippet_c05122e5127014c0
 * sample_id: seed_225_codenet_snippet_c05122e5127014c0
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
long long seed_fn_225_codenet_snip(const _Float16 *restrict P, const _Float16 *restrict Q, int n, long long K) {
    long long ok = 1000000000001LL;
    long long ng = -1;
    while (ok - ng > 1) {
        long long mid = (ok + ng) / 2;
        long long num = 0;
        for (int i = 0; i < n; i++) {
            float p = (float)P[i];
            float q = (float)Q[i];
            if (q <= 0.0f) continue;
            float prod = p * q;
            if (prod - (float)mid >= 0.0f) {
                float need = (prod - (float)mid) / q;
                long long add = (long long)need;
                if ((float)add < need) add++;
                num += add;
            }
        }
        if (num > K) ng = mid;
        else ok = mid;
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_225_codenet_snip(const _Float16 *restrict P, const _Float16 *restrict Q, int n, long long K) {
    long long ok = 1000000000001LL;
    long long ng = -1;
    if (n <= 0) return ok;

    const size_t vl = __riscv_vsetvl_e16m1((size_t)n);
    const vfloat32m2_t vzero32 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

    while (ok - ng > 1) {
        long long mid = (ok + ng) / 2;
        float midf = (float)mid;

        vint64m4_t vsum = __riscv_vmv_v_x_i64m4(0, vl);
        int i = 0;
        int vec_end = n - (int)vl;
        for (; i <= vec_end; i += (int)vl) {
            vfloat16m1_t p16 = __riscv_vle16_v_f16m1(P + i, vl);
            vfloat16m1_t q16 = __riscv_vle16_v_f16m1(Q + i, vl);
            vfloat32m2_t p32 = __riscv_vfwcvt_f_f_v_f32m2(p16, vl);
            vfloat32m2_t q32 = __riscv_vfwcvt_f_f_v_f32m2(q16, vl);

            vbool16_t m_qpos = __riscv_vmfgt_vf_f32m2_b16(q32, 0.0f, vl);
            vfloat32m2_t prod = __riscv_vfmul_vv_f32m2(p32, q32, vl);
            vfloat32m2_t diff = __riscv_vfsub_vf_f32m2(prod, midf, vl);
            vbool16_t m_ge0 = __riscv_vmfge_vf_f32m2_b16(diff, 0.0f, vl);
            vbool16_t m_valid = __riscv_vmand_mm_b16(m_qpos, m_ge0, vl);

            vfloat32m2_t need = __riscv_vfdiv_vv_f32m2_tumu(m_valid, vzero32, diff, q32, vl);
            vint32m2_t add = __riscv_vfcvt_rtz_x_f_v_i32m2(need, vl);
            vfloat32m2_t addf = __riscv_vfcvt_f_x_v_f32m2(add, vl);
            vbool16_t m_inc = __riscv_vmflt_vv_f32m2_b16(addf, need, vl);
            m_inc = __riscv_vmand_mm_b16(m_valid, m_inc, vl);
            add = __riscv_vadd_vx_i32m2_m(m_inc, add, 1, vl);

            vint64m4_t add64 = __riscv_vsext_vf2_i64m4(add, vl);
            vsum = __riscv_vadd_vv_i64m4(vsum, add64, vl);
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m4_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
        long long num = (long long)__riscv_vmv_x_s_i64m1_i64(red);

        for (; i < n; i++) {
            float p = (float)P[i];
            float q = (float)Q[i];
            if (q <= 0.0f) continue;
            float prod = p * q;
            if (prod - midf >= 0.0f) {
                float need = (prod - midf) / q;
                long long add = (long long)need;
                if ((float)add < need) add++;
                num += add;
            }
        }

        if (num > K) ng = mid;
        else ok = mid;
    }
    return ok;
}
