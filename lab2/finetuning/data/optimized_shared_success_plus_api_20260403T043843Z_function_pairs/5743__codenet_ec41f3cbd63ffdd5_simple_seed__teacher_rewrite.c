/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5743
 * Dataset record id: teacher::codenet_ec41f3cbd63ffdd5_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec41f3cbd63ffdd5_simple_seed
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
double Minkowski3(const double *restrict x, const double *restrict y, int n) {
    double fabs(double);
    double pow(double, double);

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs(x[i] - y[i]);
        sum += d * d * d;
    }
    return pow(sum, 1.0 / 3.0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double Minkowski3(const double *restrict x, const double *restrict y, int n)
{
    double pow(double, double);

    const size_t vl = __riscv_vsetvlmax_e64m1();
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vacc = vzero;
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    int i = 0;
    while (i < n) {
        const uint64_t rem = (uint64_t)(n - i);
        const vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, rem, vl);

        const vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, x + i, vl);
        const vfloat64m1_t vy = __riscv_vle64_v_f64m1_m(m, y + i, vl);

        const vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        const vfloat64m1_t vabsd = __riscv_vfabs_v_f64m1(vdiff, vl);

        const vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vabsd, vabsd, vl);
        vfloat64m1_t vcube = __riscv_vfmul_vv_f64m1(vsq, vabsd, vl);
        vcube = __riscv_vmerge_vvm_f64m1(vzero, vcube, m, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, vcube, vl);
        i += (int)vl;
    }

    const vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
    const double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    return pow(sum, 1.0 / 3.0);
}
