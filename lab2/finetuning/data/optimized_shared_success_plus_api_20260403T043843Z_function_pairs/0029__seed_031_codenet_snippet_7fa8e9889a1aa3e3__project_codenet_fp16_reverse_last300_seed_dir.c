/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0029
 * Dataset record id: seed_031_codenet_snippet_7fa8e9889a1aa3e3
 * sample_id: seed_031_codenet_snippet_7fa8e9889a1aa3e3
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
long long seed_fn_031_codenet_snip(const _Float16 *restrict comb, int stride, int a, int b, int c, int d) {
    long long ret = 0;
    int e1 = a + c - 1;
    int e2 = b + d - 1;
    if (e1 >= 62 || e2 >= 62) return -1;
    if (e1 > 0) ret += (1ll << e1) - 1;
    if (e2 > 0) ret += (1ll << e2) - 1;
    if (ret > 1000000000000ll) return -1;
    int lim_i = a < c ? a : c;
    int lim_j = b < d ? b : d;
    for (int i = 1; i <= lim_i; i++) {
        for (int j = 1; j <= lim_j; j++) {
            float x1 = (float)comb[a * stride + i];
            float x2 = (float)comb[b * stride + j];
            float x3 = (float)comb[c * stride + i];
            float x4 = (float)comb[d * stride + j];
            float t1 = x1 * x2;
            t1 = t1 * x3;
            t1 = t1 * x4;
            if (t1 > 1.0e12f) return -1;
            ret += (long long)t1;
            if (ret > 1000000000000ll) return -1;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_031_codenet_snip(const _Float16 *restrict comb, int stride, int a, int b, int c, int d) {
    long long ret = 0;
    int e1 = a + c - 1;
    int e2 = b + d - 1;
    if (e1 >= 62 || e2 >= 62) return -1;
    if (e1 > 0) ret += (1ll << e1) - 1;
    if (e2 > 0) ret += (1ll << e2) - 1;
    if (ret > 1000000000000ll) return -1;
    int lim_i = a < c ? a : c;
    int lim_j = b < d ? b : d;
    if (lim_i <= 0 || lim_j <= 0) return ret;

    ptrdiff_t s = (ptrdiff_t)stride;
    const _Float16 *row_a = comb + (ptrdiff_t)a * s;
    const _Float16 *row_b = comb + (ptrdiff_t)b * s;
    const _Float16 *row_c = comb + (ptrdiff_t)c * s;
    const _Float16 *row_d = comb + (ptrdiff_t)d * s;

    size_t lim_j_sz = (size_t)lim_j;
    size_t vlmax = __riscv_vsetvl_e64m4(lim_j_sz);
    for (int i = 1; i <= lim_i; i++) {
        float k = (float)row_a[i] * (float)row_c[i];
        vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vlmax);
        for (size_t j = 1; j <= lim_j_sz;) {
            size_t vl = __riscv_vsetvl_e64m4(lim_j_sz - j + 1);
            vfloat16m1_t vb = __riscv_vle16_v_f16m1(row_b + j, vl);
            vfloat16m1_t vd = __riscv_vle16_v_f16m1(row_d + j, vl);
            vfloat32m2_t prod = __riscv_vfwmul_vv_f32m2(vb, vd, vl);
            prod = __riscv_vfmul_vf_f32m2(prod, k, vl);
            vbool16_t too_big = __riscv_vmfgt_vf_f32m2_b16(prod, 1.0e12f, vl);
            if (__riscv_vfirst_m_b16(too_big, vl) >= 0) return -1;
            vfloat64m4_t prod64 = __riscv_vfwcvt_f_f_v_f64m4(prod, vl);
            vint64m4_t inc = __riscv_vfcvt_rtz_x_f_v_i64m4(prod64, vl);
            vacc = __riscv_vadd_vv_i64m4(vacc, inc, vl);
            j += vl;
        }
        vint64m1_t red = __riscv_vredsum_vs_i64m4_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        ret += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        if (ret > 1000000000000ll) return -1;
    }
    return ret;
}
