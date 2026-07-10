/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1330
 * Dataset record id: teacher::codenet_2f9d13b88613cc5a_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f9d13b88613cc5a_simple_seed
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
void solve(long long x, long long n, const double *restrict v, double *restrict val) {
    double m = 0.0;
    long long start = n - x + 1;
    for (long long i = start; i <= n; ++i) {
        m += v[i];
    }
    m /= (double)x;
    val[x] = m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(long long x, long long n, const double *restrict v, double *restrict val)
{
    double m = 0.0;
    long long start = n - x + 1;

    if (x > 0) {
        const double *ptr = v + start;
        size_t count = (size_t)x;
        size_t vl = __riscv_vsetvl_e64m1(count);

        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);
        size_t i = 0;
        for (; i + vl <= count; i += vl) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(ptr + i, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        __riscv_vse64_v_f64m1(&m, vsum, 1);

        for (; i < count; ++i) {
            m += ptr[i];
        }
    }

    m /= (double)x;
    val[x] = m;
}
