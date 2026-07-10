/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0269
 * Dataset record id: seed_288_codenet_snippet_63defcd874fc18b1
 * sample_id: seed_288_codenet_snippet_63defcd874fc18b1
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
long long seed_fn_288_codenet_snip(const _Float16 *restrict p, long long a, float mid)
{
    long long ans = 0;
    if (mid == 0.0f) {
        for (long long i = 0; i < a; i++) {
            ans += (long long)((float)p[i] * 3.0f);
        }
    } else {
        for (long long i = 0; i < a; i++) {
            ans += (long long)((float)p[i] / mid);
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_288_codenet_snip(const _Float16 *restrict p, long long a, float mid)
{
    if (a <= 0) {
        return 0;
    }

    size_t n = (size_t)a;
    size_t vl = __riscv_vsetvl_e16m1(n);

    vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vl);

    if (mid == 0.0f) {
        size_t n_vec = (n / vl) * vl;
        size_t i = 0;
        for (; i < n_vec; i += vl) {
            vfloat16m1_t vp16 = __riscv_vle16_v_f16m1(p + i, vl);
            vfloat32m2_t vp32 = __riscv_vfwcvt_f_f_v_f32m2(vp16, vl);
            vfloat32m2_t vres = __riscv_vfmul_vf_f32m2(vp32, 3.0f, vl);
            vint64m4_t vint = __riscv_vfwcvt_rtz_x_f_v_i64m4(vres, vl);
            vacc = __riscv_vadd_vv_i64m4(vacc, vint, vl);
        }
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m4_i64m1(vacc, vzero64, vl);
        long long ans = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
        for (; i < n; ++i) {
            ans += (long long)((float)p[i] * 3.0f);
        }
        return ans;
    } else {
        size_t n_vec = (n / vl) * vl;
        size_t i = 0;
        for (; i < n_vec; i += vl) {
            vfloat16m1_t vp16 = __riscv_vle16_v_f16m1(p + i, vl);
            vfloat32m2_t vp32 = __riscv_vfwcvt_f_f_v_f32m2(vp16, vl);
            vfloat32m2_t vres = __riscv_vfdiv_vf_f32m2(vp32, mid, vl);
            vint64m4_t vint = __riscv_vfwcvt_rtz_x_f_v_i64m4(vres, vl);
            vacc = __riscv_vadd_vv_i64m4(vacc, vint, vl);
        }
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m4_i64m1(vacc, vzero64, vl);
        long long ans = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
        for (; i < n; ++i) {
            ans += (long long)((float)p[i] / mid);
        }
        return ans;
    }
}
