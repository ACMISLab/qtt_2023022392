/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0028
 * Dataset record id: seed_030_codenet_snippet_9ce3d2e621d1d61b
 * sample_id: seed_030_codenet_snippet_9ce3d2e621d1d61b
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
long long seed_fn_030_codenet_snip(const _Float16 *restrict C, int stride, int a, int b, int c, int d) {
    if (stride <= 0 || a < 0 || b < 0 || c < 0 || d < 0) {
        return -1;
    }
    int sh = b + d - 1;
    if (sh < 0 || sh >= 62) {
        return -1;
    }
    long long ret = (1ll << sh) - 1ll;
    if (ret > 1000000000000ll) {
        return -1;
    }
    int imax = a < c ? a : c;
    int jmax = b < d ? b : d;
    for (int i = 1; i <= imax; i++) {
        for (int j = 1; j <= jmax; j++) {
            float x1 = (float)C[a * stride + i];
            float x2 = (float)C[b * stride + j];
            float x3 = (float)C[c * stride + i];
            float x4 = (float)C[d * stride + j];
            double prod = (double)x1 * (double)x2 * (double)x3 * (double)x4;
            if (prod > 1.0e12) {
                return -1;
            }
            long long t1 = (long long)prod;
            ret += t1;
            if (ret > 1000000000000ll) {
                return -1;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_030_codenet_snip(const _Float16 *restrict C, int stride, int a, int b, int c, int d) {
    if (stride <= 0 || a < 0 || b < 0 || c < 0 || d < 0) {
        return -1;
    }
    int sh = b + d - 1;
    if (sh < 0 || sh >= 62) {
        return -1;
    }
    long long ret = (1ll << sh) - 1ll;
    if (ret > 1000000000000ll) {
        return -1;
    }
    int imax = a < c ? a : c;
    int jmax = b < d ? b : d;
    if (imax <= 0 || jmax <= 0) {
        return ret;
    }

    ptrdiff_t s = (ptrdiff_t)stride;
    const _Float16 *row_a = C + (ptrdiff_t)a * s;
    const _Float16 *row_b = C + (ptrdiff_t)b * s;
    const _Float16 *row_c = C + (ptrdiff_t)c * s;
    const _Float16 *row_d = C + (ptrdiff_t)d * s;

    size_t jmax_sz = (size_t)jmax;
    size_t vlmax = __riscv_vsetvl_e64m4(jmax_sz);
    for (int i = 1; i <= imax; i++) {
        double dx1 = (double)(float)row_a[i];
        double dx3 = (double)(float)row_c[i];
        vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vlmax);
        for (size_t j = 1; j <= jmax_sz;) {
            size_t vl = __riscv_vsetvl_e64m4(jmax_sz - j + 1);
            vfloat16m1_t vx2h = __riscv_vle16_v_f16m1(row_b + j, vl);
            vfloat16m1_t vx4h = __riscv_vle16_v_f16m1(row_d + j, vl);
            vfloat32m2_t vx2 = __riscv_vfwcvt_f_f_v_f32m2(vx2h, vl);
            vfloat32m2_t vx4 = __riscv_vfwcvt_f_f_v_f32m2(vx4h, vl);
            vfloat64m4_t vx2d = __riscv_vfwcvt_f_f_v_f64m4(vx2, vl);
            vfloat64m4_t vx4d = __riscv_vfwcvt_f_f_v_f64m4(vx4, vl);

            vfloat64m4_t prod = __riscv_vfmul_vf_f64m4(vx2d, dx1, vl);
            prod = __riscv_vfmul_vf_f64m4(prod, dx3, vl);
            prod = __riscv_vfmul_vv_f64m4(prod, vx4d, vl);

            vbool16_t too_big = __riscv_vmfgt_vf_f64m4_b16(prod, 1.0e12, vl);
            if (__riscv_vfirst_m_b16(too_big, vl) >= 0) {
                return -1;
            }

            vint64m4_t inc = __riscv_vfcvt_rtz_x_f_v_i64m4(prod, vl);
            vacc = __riscv_vadd_vv_i64m4(vacc, inc, vl);
            j += vl;
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m4_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        ret += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        if (ret > 1000000000000ll) {
            return -1;
        }
    }
    return ret;
}
