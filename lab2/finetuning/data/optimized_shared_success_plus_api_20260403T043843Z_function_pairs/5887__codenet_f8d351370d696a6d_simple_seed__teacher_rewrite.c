/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5887
 * Dataset record id: teacher::codenet_f8d351370d696a6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_f8d351370d696a6d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double simple_seed_fp_fix(const double *v, double *out, int n, int a, double s, int bgn) {
    if (n <= 0 || a <= 0 || a > n) return 0.0;
    double ref = v[a - 1];
    double ans0 = s / (double)a;
    int end = a - 1;
    int active = 1;
    double acc = 0.0;
    double use_acc = (bgn == 0) ? 1.0 : 0.0;
    for (int i = 0; i < n; ++i) {
        double x = v[i];
        double y = x * ans0;
        out[i] = y;
        acc += y * use_acc;
        if (i >= a) {
            int eq = (x == ref);
            if (active && eq) end = i;
            if (active && !eq) active = 0;
        }
    }
    return (bgn == 0) ? (acc + (double)(end - (a - 1))) : ((double)(end + 1) * ans0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp_fix(const double *v, double *out, int n, int a, double s, int bgn)
{
    if (n <= 0 || a <= 0 || a > n) return 0.0;

    const double ref = v[a - 1];
    const double ans0 = s / (double)a;

    int end = a - 1;
    for (int i = a; i < n; ++i) {
        if (v[i] == ref) {
            end = i;
        } else {
            break;
        }
    }

    if (bgn == 0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vl);
            vfloat64m1_t vy = __riscv_vfmul_vf_f64m1(vx, ans0, vl);
            __riscv_vse64_v_f64m1(out + i, vy, vl);
            vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vy, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e64m1(vlmax);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        double acc = __riscv_vfmv_f_s_f64m1_f64(vsum);
        return acc + (double)(end - (a - 1));
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + i, vl);
        vfloat64m1_t vy = __riscv_vfmul_vf_f64m1(vx, ans0, vl);
        __riscv_vse64_v_f64m1(out + i, vy, vl);
        i += (int)vl;
    }

    return ((double)(end + 1) * ans0);
}
