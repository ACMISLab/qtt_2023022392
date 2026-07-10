/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5805
 * Dataset record id: teacher::codenet_f23d30b6706c87ff_simple_seed::grounded_direct_v1
 * sample_id: codenet_f23d30b6706c87ff_simple_seed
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
long long rvv_seed_binary_search_fp_v1(const float *restrict x, int n, long long length)
{
    double num = 0.0;
    for (int i = 0; i < n; ++i) {
        num += (double)x[i];
    }

    long long start = 1, end = 1000000000LL;
    long long ans = 0;

    while (start <= end) {
        long long mid_ll = start + (end - start) / 2;
        double mid = (double)mid_ll;

        double q = num / mid;
        long long ceil_q = (long long)q;
        ceil_q += ((double)ceil_q < q);

        int ok = (ceil_q <= length);

        ans = ok ? (mid_ll - 1) : ans;
        end = ok ? (mid_ll - 1) : end;
        start = ok ? start : (mid_ll + 1);
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long rvv_seed_binary_search_fp_v1(const float *restrict x, int n, long long length)
{
    double num = 0.0;

    if (n > 0) {
        size_t nn = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e32mf2(nn);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        size_t i = 0;
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32mf2(nn - i);
            vfloat32mf2_t vx = __riscv_vle32_v_f32mf2(x + i, vl);
            vfloat64m1_t vd = __riscv_vfwcvt_f_f_v_f64m1(vx, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vd, vl);
            i += vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        num = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    long long start = 1, end = 1000000000LL;
    long long ans = 0;

    while (start <= end) {
        long long mid_ll = start + (end - start) / 2;
        double mid = (double)mid_ll;

        double q = num / mid;
        long long ceil_q = (long long)q;
        ceil_q += ((double)ceil_q < q);

        int ok = (ceil_q <= length);

        ans = ok ? (mid_ll - 1) : ans;
        end = ok ? (mid_ll - 1) : end;
        start = ok ? start : (mid_ll + 1);
    }

    return ans;
}
