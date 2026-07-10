/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7263
 * Dataset record id: teacher::codenet_459fec3ecca9f707_simple_seed::grounded_direct_v1
 * sample_id: codenet_459fec3ecca9f707_simple_seed
 * split: test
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
void rvv_seed_precompute_twiddles_fp(int LG, int fl, double *restrict was_re, double *restrict was_im)
{
    extern double cos(double);
    extern double sin(double);

    if (LG <= 0) return;

    const double PI = 3.14159265358979323846264338327950288;
    const int dir = (fl > 0) ? 1 : 0;
    const int max_j = 1 << (LG - 1);

    for (int len = 1; len <= LG; ++len)
    {
        const unsigned denom = 1u << (unsigned)len;
        const double ang = (2.0 * PI / (double)denom) * (double)fl;
        const double wlen_re = cos(ang);
        const double wlen_im = sin(ang);

        double w_re = 1.0;
        double w_im = 0.0;

        const int limit = 1 << (len - 1);
        for (int j = 0; j < limit; ++j)
        {
            const int idx = ((dir * (LG + 1) + len) * max_j + j);
            was_re[idx] = w_re;
            was_im[idx] = w_im;

            const double nw_re = w_re * wlen_re - w_im * wlen_im;
            const double nw_im = w_re * wlen_im + w_im * wlen_re;
            w_re = nw_re;
            w_im = nw_im;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_precompute_twiddles_fp(int LG, int fl, double *restrict was_re, double *restrict was_im)
{
double cos(double);
double sin(double);

    if (LG <= 0) return;

    const double PI = 3.14159265358979323846264338327950288;
    const int dir = (fl > 0) ? 1 : 0;
    const int max_j = 1 << (LG - 1);

    for (int len = 1; len <= LG; ++len) {
        const unsigned denom = 1u << (unsigned)len;
        const double ang = (2.0 * PI / (double)denom) * (double)fl;
        const double wlen_re = cos(ang);
        const double wlen_im = sin(ang);

        double w_re = 1.0;
        double w_im = 0.0;

        const int limit = 1 << (len - 1);
        const int base = ((dir * (LG + 1) + len) * max_j);

        const size_t vlmax = __riscv_vsetvlmax_e64m1();
        double pw_re[vlmax];
        double pw_im[vlmax];
        pw_re[0] = 1.0;
        pw_im[0] = 0.0;
        for (size_t k = 1; k < vlmax; ++k) {
            const double pr = pw_re[k - 1];
            const double pi = pw_im[k - 1];
            pw_re[k] = pr * wlen_re - pi * wlen_im;
            pw_im[k] = pr * wlen_im + pi * wlen_re;
        }

        const vfloat64m1_t vpr_full = __riscv_vle64_v_f64m1(pw_re, vlmax);
        const vfloat64m1_t vpi_full = __riscv_vle64_v_f64m1(pw_im, vlmax);

        const double pr_last = pw_re[vlmax - 1];
        const double pi_last = pw_im[vlmax - 1];
        const double pow_full_re = pr_last * wlen_re - pi_last * wlen_im;
        const double pow_full_im = pr_last * wlen_im + pi_last * wlen_re;

        int j = 0;
        for (; j + (int)vlmax <= limit; j += (int)vlmax) {
            size_t vl = vlmax;

            vfloat64m1_t vout_re = __riscv_vfmul_vf_f64m1(vpr_full, w_re, vl);
            vout_re = __riscv_vfmacc_vf_f64m1(vout_re, -w_im, vpi_full, vl);

            vfloat64m1_t vout_im = __riscv_vfmul_vf_f64m1(vpi_full, w_re, vl);
            vout_im = __riscv_vfmacc_vf_f64m1(vout_im, w_im, vpr_full, vl);

            __riscv_vse64_v_f64m1(was_re + (ptrdiff_t)base + j, vout_re, vl);
            __riscv_vse64_v_f64m1(was_im + (ptrdiff_t)base + j, vout_im, vl);

            const double nw_re = w_re * pow_full_re - w_im * pow_full_im;
            const double nw_im = w_re * pow_full_im + w_im * pow_full_re;
            w_re = nw_re;
            w_im = nw_im;
        }

        if (j < limit) {
            const size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - j));
            vfloat64m1_t vpr = __riscv_vle64_v_f64m1(pw_re, vl);
            vfloat64m1_t vpi = __riscv_vle64_v_f64m1(pw_im, vl);

            vfloat64m1_t vout_re = __riscv_vfmul_vf_f64m1(vpr, w_re, vl);
            vout_re = __riscv_vfmacc_vf_f64m1(vout_re, -w_im, vpi, vl);

            vfloat64m1_t vout_im = __riscv_vfmul_vf_f64m1(vpi, w_re, vl);
            vout_im = __riscv_vfmacc_vf_f64m1(vout_im, w_im, vpr, vl);

            __riscv_vse64_v_f64m1(was_re + (ptrdiff_t)base + j, vout_re, vl);
            __riscv_vse64_v_f64m1(was_im + (ptrdiff_t)base + j, vout_im, vl);
        }
    }
}
