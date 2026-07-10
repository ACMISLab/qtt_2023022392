/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3232
 * Dataset record id: teacher::codenet_7a7875ef5b6f7c0a_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a7875ef5b6f7c0a_simple_seed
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
double max_point_distance(const double *px, const double *py, int n) {
    double ans = 0.0;
    if (n <= 0) return 0.0;
    for (int i = 0; i < n; ++i) {
        double x = px[i];
        double y = py[i];
        double r = __builtin_sqrt(x * x + y * y);
        if (r > ans) ans = r;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_point_distance(const double *px, const double *py, int n)
{
    if (n <= 0) return 0.0;

    unsigned long vlmax = __riscv_vsetvl_e64m1((unsigned long)-1);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(px + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(py + i, vl);

        vfloat64m1_t vx2 = __riscv_vfmul_vv_f64m1(vx, vx, vl);
        vfloat64m1_t vy2 = __riscv_vfmul_vv_f64m1(vy, vy, vl);
        vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vx2, vy2, vl);
        vfloat64m1_t vr = __riscv_vfsqrt_v_f64m1(vsum, vl);

        vmax = __riscv_vfmax_vv_f64m1(vmax, vr, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vzero, vlmax);
    double ans;
    __riscv_vse64_v_f64m1(&ans, vred, 1);
    return ans;
}
