/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2781
 * Dataset record id: teacher::codenet_6664089debd1c51c_simple_seed::grounded_direct_v1
 * sample_id: codenet_6664089debd1c51c_simple_seed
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
double mean_f64(const double *restrict a, int n)
{
    double q = 0.0;
    for (int j = 0; j < n; j++) {
        q += a[j];
    }
    double p = q / (double)n;
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double mean_f64(const double *restrict a, int n)
{
    double q = 0.0;
    if (n <= 0) {
        return q / (double)n;
    }

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    if (vlmax == 0) {
        for (int j = 0; j < n; ++j) {
            q += a[j];
        }
        return q / (double)n;
    }

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    size_t nsz = (size_t)n;
    size_t step = vlmax;

    while (i + step <= nsz) {
        size_t vl = __riscv_vsetvl_e64m1(step);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(a + i, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
        i += step;
    }

    size_t rem = nsz - i;
    if (rem) {
        size_t vl = __riscv_vsetvl_e64m1(step);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, rem, vl);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, a + i, vl);
        vacc = __riscv_vfadd_vv_f64m1_m(m, vacc, vx, vl);
    }

    size_t vl = __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, v0, vl);
    __riscv_vse64_v_f64m1(&q, vsum, 1);

    return q / (double)n;
}
