/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6372
 * Dataset record id: teacher::codenet_89480bbcc3510df4_simple_seed::skeleton_first_v1
 * sample_id: codenet_89480bbcc3510df4_simple_seed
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
double lp_distance_f64(const double *restrict v1, const double *restrict v2, int n, double p)
{
    double res = 0.0;
    for (int i = 0; i < n; ++i)
    {
        res += pow(fabs(v1[i] - v2[i]), p);
    }
    return pow(res, 1.0 / p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double lp_distance_f64(const double *restrict v1, const double *restrict v2, int n, double p)
{
    double res = 0.0;
    if (n <= 0) {
        return pow(res, 1.0 / p);
    }

    if (p == 1.0 || p == 2.0 || p == 3.0 || p == 4.0) {
        size_t vlmax = __riscv_vsetvlmax_e64m1();
        if (vlmax > (size_t)n) {
            vlmax = (size_t)n;
        }

        const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int i = 0; i < n; i += (int)vlmax) {
            const unsigned rem = (unsigned)(n - i);
            const vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)rem, vlmax);

            const vfloat64m1_t a = __riscv_vle64_v_f64m1_m(m, v1 + i, vlmax);
            const vfloat64m1_t b = __riscv_vle64_v_f64m1_m(m, v2 + i, vlmax);
            const vfloat64m1_t d = __riscv_vfsub_vv_f64m1(a, b, vlmax);
            const vfloat64m1_t ad = __riscv_vfabs_v_f64m1(d, vlmax);

            vfloat64m1_t term;
            if (p == 1.0) {
                term = ad;
            } else {
                const vfloat64m1_t sq = __riscv_vfmul_vv_f64m1(ad, ad, vlmax);
                if (p == 2.0) {
                    term = sq;
                } else if (p == 3.0) {
                    term = __riscv_vfmul_vv_f64m1(sq, ad, vlmax);
                } else {
                    term = __riscv_vfmul_vv_f64m1(sq, sq, vlmax);
                }
            }

            vacc = __riscv_vfadd_vv_f64m1_m(m, vacc, term, vlmax);
        }

        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        const vfloat64m1_t vs = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        res = __riscv_vfmv_f_s_f64m1_f64(vs);

        if (p == 1.0) {
            return res;
        }
        if (p == 2.0) {
            return __builtin_sqrt(res);
        }
        return pow(res, 1.0 / p);
    }

    for (int i = 0; i < n; ++i) {
        res += pow(__builtin_fabs(v1[i] - v2[i]), p);
    }
    return pow(res, 1.0 / p);
}
