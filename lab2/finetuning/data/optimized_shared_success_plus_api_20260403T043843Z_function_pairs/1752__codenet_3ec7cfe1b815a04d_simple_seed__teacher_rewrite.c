/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1752
 * Dataset record id: teacher::codenet_3ec7cfe1b815a04d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3ec7cfe1b815a04d_simple_seed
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
double simple_seed_variance_fp(const float *restrict score, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double)score[i];
    }

    double m = sum / (double)n;

    double sigma = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)score[i] - m;
        sigma += d * d;
    }

    double ss = sigma / (double)n;
    return ss;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_variance_fp(const float *restrict score, int n)
{
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    vfloat64m1_t vsum_acc = vzero;
    for (int i = 0; i < n; ) {
        size_t vl32 = __riscv_vsetvl_e32mf2((size_t)(n - i));
        vfloat32mf2_t vx32 = __riscv_vle32_v_f32mf2(score + i, vl32);

        size_t vl64 = __riscv_vsetvl_e64m1(vl32);
        vfloat64m1_t vx64 = __riscv_vfwcvt_f_f_v_f64m1(vx32, vl64);
        vsum_acc = __riscv_vfadd_vv_f64m1(vsum_acc, vx64, vl64);

        i += (int)vl32;
    }

    vfloat64m1_t vsum_red = __riscv_vfredusum_vs_f64m1_f64m1(vsum_acc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    double tmp[1];
    __riscv_vse64_v_f64m1(tmp, vsum_red, vl1);
    double sum = tmp[0];

    double m = sum / (double)n;

    vfloat64m1_t vsigma_acc = vzero;
    for (int i = 0; i < n; ) {
        size_t vl32 = __riscv_vsetvl_e32mf2((size_t)(n - i));
        vfloat32mf2_t vx32 = __riscv_vle32_v_f32mf2(score + i, vl32);

        size_t vl64 = __riscv_vsetvl_e64m1(vl32);
        vfloat64m1_t vx64 = __riscv_vfwcvt_f_f_v_f64m1(vx32, vl64);
        vfloat64m1_t vd = __riscv_vfadd_vf_f64m1(vx64, -m, vl64);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl64);
        vsigma_acc = __riscv_vfadd_vv_f64m1(vsigma_acc, vsq, vl64);

        i += (int)vl32;
    }

    vfloat64m1_t vsigma_red = __riscv_vfredusum_vs_f64m1_f64m1(vsigma_acc, vzero, vlmax);
    __riscv_vse64_v_f64m1(tmp, vsigma_red, vl1);
    double sigma = tmp[0];
    return sigma / (double)n;
}
