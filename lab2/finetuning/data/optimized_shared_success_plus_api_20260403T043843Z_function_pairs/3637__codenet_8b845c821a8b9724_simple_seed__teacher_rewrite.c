/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3637
 * Dataset record id: teacher::codenet_8b845c821a8b9724_simple_seed::grounded_direct_v1
 * sample_id: codenet_8b845c821a8b9724_simple_seed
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
double rvv_seed_pairwise_dist_sum_scaled_fp(int N, const double *restrict x)
{
    double dsum = 0.0;
    if (N <= 1) return 0.0;

    const double scale = 2.0 / (double)N;

    for (int i = 1; i <= N; ++i) {
        const double xi = x[i];
        for (int j = i + 1; j <= N; ++j) {
            const double diff = xi - x[j];
            const double dij = diff < 0.0 ? -diff : diff;
            dsum += dij * scale;
        }
    }

    return dsum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_pairwise_dist_sum_scaled_fp(int N, const double *restrict x)
{
    if (N <= 1) return 0.0;

    const double scale = 2.0 / (double)N;
    double dsum = 0.0;

    for (int i = 1; i <= N; ++i) {
        int j = i + 1;
        if (j > N) continue;

        const double xi = x[i];
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)(N - j + 1));
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        while (j <= N) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(N - j + 1));
            vfloat64m1_t vxj = __riscv_vle64_v_f64m1(x + j, vl);
            vfloat64m1_t vdiff = __riscv_vfsub_vf_f64m1(vxj, xi, vl);
            vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
            vfloat64m1_t vscaled = __riscv_vfmul_vf_f64m1(vabs, scale, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vscaled, vl);
            j += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        dsum += __riscv_vfmv_f_s_f64m1_f64(vsum);
    }

    return dsum;
}
