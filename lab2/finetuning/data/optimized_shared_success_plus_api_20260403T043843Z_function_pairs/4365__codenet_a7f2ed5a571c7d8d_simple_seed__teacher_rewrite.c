/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4365
 * Dataset record id: teacher::codenet_a7f2ed5a571c7d8d_simple_seed::grounded_direct_v1
 * sample_id: codenet_a7f2ed5a571c7d8d_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict ten, int n, double m) {
    double a = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = ten[i] - m;
        a += d * d;
    }
    a /= (double)n;
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict ten, int n, double m)
{
    if (n == 0) {
        return 0.0 / 0.0;
    }
    if (n < 0) {
        return 0.0 / (double)n;
    }

    size_t vl = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vl);

    size_t i = 0;
    size_t n_s = (size_t)n;
    size_t limit = n_s - (n_s % vl);

    for (; i < limit; i += vl) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(ten + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, m, vl);
        vsum = __riscv_vfmacc_vv_f64m1(vsum, vd, vd, vl);
    }

    if (i < n_s) {
        size_t remaining = n_s - i;
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vbool64_t mask = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vl);

        vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(mask, ten + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, m, vl);
        vsum = __riscv_vfmacc_vv_f64m1_m(mask, vsum, vd, vd, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vl);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vred, 1);

    return sum / (double)n;
}
