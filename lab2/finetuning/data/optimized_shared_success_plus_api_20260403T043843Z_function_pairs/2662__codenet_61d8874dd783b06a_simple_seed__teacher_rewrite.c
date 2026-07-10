/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2662
 * Dataset record id: teacher::codenet_61d8874dd783b06a_simple_seed::grounded_direct_v1
 * sample_id: codenet_61d8874dd783b06a_simple_seed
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
double p_norm_fp_simple_seed(const double *restrict v, int len, int n) {
    double s = 0.0;
    for (int i = 0; i < len; ++i) {
        s += pow(v[i], (double)n);
    }
    return pow(s, 1.0 / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double p_norm_fp_simple_seed(const double *restrict v, int len, int n)
{
    if (len <= 0) {
        return pow(0.0, 1.0 / (double)n);
    }

    const int neg_exp = (n < 0);
    unsigned int exp = (unsigned int)n;
    if (neg_exp) {
        exp = (unsigned int)(-exp);
    }

    const size_t len_u = (size_t)len;
    const size_t vlmax = __riscv_vsetvl_e64m1(len_u);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    while (i < len_u) {
        const size_t vl = __riscv_vsetvl_e64m1(len_u - i);

        const vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vl);

        vfloat64m1_t vres = __riscv_vfmv_v_f_f64m1(1.0, vl);
        vfloat64m1_t vbase = vx;
        unsigned int e = exp;
        while (e != 0u) {
            if ((e & 1u) != 0u) {
                vres = __riscv_vfmul_vv_f64m1(vres, vbase, vl);
            }
            e >>= 1;
            if (e != 0u) {
                vbase = __riscv_vfmul_vv_f64m1(vbase, vbase, vl);
            }
        }

        if (neg_exp && exp != 0u) {
            const vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
            vres = __riscv_vfdiv_vv_f64m1(vone, vres, vl);
        }

        vsum = __riscv_vfadd_vv_f64m1(vsum, vres, vl);
        i += vl;
    }

    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    const vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    const double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    return pow(sum, 1.0 / (double)n);
}
