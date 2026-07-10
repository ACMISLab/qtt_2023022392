/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6382
 * Dataset record id: teacher::codenet_a209886eb046aa24_simple_seed::skeleton_first_v1
 * sample_id: codenet_a209886eb046aa24_simple_seed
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
double sum_dp_last_row_tail(int n, const double *restrict dp)
{
    int ld = n + 1;
    double ans = 0.0;
    for (int i = (n + 1) / 2; i <= n; i += 1) {
        ans += dp[(size_t)n * (size_t)ld + (size_t)i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sum_dp_last_row_tail(int n, const double *restrict dp)
{
    int ld = n + 1;
    int start = (n + 1) / 2;
    if (start > n) {
        return 0.0;
    }

    const double *base = dp + (size_t)n * (size_t)ld + (size_t)start;
    size_t remaining = (size_t)(n - start + 1);

    size_t vlmax = __riscv_vsetvl_e64m1(remaining);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (size_t off = 0; off < remaining; ) {
        size_t vl = __riscv_vsetvl_e64m1(remaining - off);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(base + off, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
        off += vl;
    }

    vfloat64m1_t vsum0 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vsum0, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vsum);
}
