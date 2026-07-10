/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5971
 * Dataset record id: teacher::codenet_04df7e4add2a68c1_simple_seed::whitelist_strict_v1
 * sample_id: codenet_04df7e4add2a68c1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
long long codenet_simple_seed_fp_v1_simple_seed(const float *restrict s, int n, long long max_x) {
    long long d = 0;
    long long res = 0;
    double val = 1.0e300;

    const long long nn = (long long)n;
    long long p10 = 10; /* 10^(d+1) with d=0 */
    long long x = p10 * (nn / p10 + 1) - 1;

    while (d < (long long)n && x <= max_x) {
        double denom = (double)s[d];
        denom = (denom != 0.0) ? denom : 1.0;

        double tmp = (double)x / denom;
        if (tmp < val) {
            val = tmp;
            res = x;
        }

        ++d;
        if (p10 <= 922337203685477580LL) {
            p10 *= 10;
        } else {
            p10 = 9223372036854775807LL;
        }
        x = p10 * (nn / p10 + 1) - 1;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long codenet_simple_seed_fp_v1_simple_seed(const float *restrict s, int n, long long max_x)
{
    const long long nn = (long long)n;
    long long res = 0;
    double val = 1.0e300;
    if (nn <= 0) return 0;

    long long d = 0;
    long long p10 = 10; /* 10^(d+1) with d=0 */
    long long x = p10 * (nn / p10 + 1) - 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)nn);
    if (vlmax == 0) {
        while (d < nn && x <= max_x) {
            double denom = (double)s[d];
            denom = (denom != 0.0) ? denom : 1.0;

            double tmp = (double)x / denom;
            if (tmp < val) {
                val = tmp;
                res = x;
            }

            ++d;
            if (p10 <= 922337203685477580LL) {
                p10 *= 10;
            } else {
                p10 = 9223372036854775807LL;
            }
            x = p10 * (nn / p10 + 1) - 1;
        }
        return res;
    }

    long x_buf[vlmax];
    double min_buf[vlmax];
    long bestx_buf[vlmax];

    vfloat64m2_t vmin = __riscv_vfmv_v_f_f64m2(val, vlmax);
    vint64m2_t vbestx = __riscv_vmv_v_x_i64m2(0, vlmax);

    while (d < nn && x <= max_x) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nn - d));
        long long p10_tmp = p10;
        long long x_tmp = x;
        size_t k = 0;
        while (k < vl && x_tmp <= max_x) {
            x_buf[k] = (long)x_tmp;
            if (p10_tmp <= 922337203685477580LL) {
                p10_tmp *= 10;
            } else {
                p10_tmp = 9223372036854775807LL;
            }
            x_tmp = p10_tmp * (nn / p10_tmp + 1) - 1;
            ++k;
        }

        if (k == 0) break;

        vl = __riscv_vsetvl_e32m1(k);
        vfloat32m1_t vs = __riscv_vle32_v_f32m1(s + d, vl);
        vfloat64m2_t vden = __riscv_vfwcvt_f_f_v_f64m2(vs, vl);
        vbool32_t mask_zero = __riscv_vmfeq_vf_f64m2_b32(vden, 0.0, vl);
        vden = __riscv_vfmerge_vfm_f64m2(vden, 1.0, mask_zero, vl);

        vint64m2_t vx_i = __riscv_vle64_v_i64m2(x_buf, vl);
        vfloat64m2_t vx_f = __riscv_vfcvt_f_x_v_f64m2(vx_i, vl);
        vfloat64m2_t vtmp = __riscv_vfdiv_vv_f64m2(vx_f, vden, vl);

        vbool32_t mask_lt = __riscv_vmflt_vv_f64m2_b32(vtmp, vmin, vl);
        vmin = __riscv_vmerge_vvm_f64m2(vmin, vtmp, mask_lt, vl);
        vbestx = __riscv_vmerge_vvm_i64m2(vbestx, vx_i, mask_lt, vl);

        d += (long long)k;
        p10 = p10_tmp;
        x = x_tmp;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    __riscv_vse64_v_f64m2(min_buf, vmin, vlmax);
    __riscv_vse64_v_i64m2(bestx_buf, vbestx, vlmax);

    for (size_t i = 0; i < vlmax; ++i) {
        double t = min_buf[i];
        long long bx = (long long)bestx_buf[i];
        if (t < val) {
            val = t;
            res = bx;
        } else if (t == val && bx < res) {
            res = bx;
        }
    }

    return res;
}
