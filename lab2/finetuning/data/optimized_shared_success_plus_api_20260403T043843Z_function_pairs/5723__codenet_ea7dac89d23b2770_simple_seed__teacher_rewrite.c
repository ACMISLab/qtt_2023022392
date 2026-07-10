/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5723
 * Dataset record id: teacher::codenet_ea7dac89d23b2770_simple_seed::grounded_direct_v1
 * sample_id: codenet_ea7dac89d23b2770_simple_seed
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
double minkowsky2(int n, const float *restrict x, const float *restrict y) {
    double sqrt(double);

    double ret = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i] - (double)y[i];
        ret += d * d;
    }
    return sqrt(ret);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkowsky2(int n, const float *restrict x, const float *restrict y)
{
    double sqrt(double);

    if (n <= 0) {
        return 0.0;
    }

    size_t nn = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(nn);

    vl = __riscv_vsetvl_e64m2(vl);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vl);

    (void)__riscv_vsetvl_e32m1(vl);

    size_t i = 0;
    while (i + vl <= nn) {
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vy, vl);
        vacc = __riscv_vfwmacc_vv_f64m2(vacc, vdiff, vdiff, vl);
        i += vl;
    }

    size_t tail = nn - i;
    if (tail) {
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)tail, vl);

        vfloat32m1_t vx = __riscv_vle32_v_f32m1_m(m, x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1_m(m, y + i, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vy, vl);
        vacc = __riscv_vfwmacc_vv_f64m2_m(m, vacc, vdiff, vdiff, vl);
    }

    (void)__riscv_vsetvl_e64m2(vl);
    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m2_f64m1(vacc, v0, vl);
    double ret = __riscv_vfmv_f_s_f64m1_f64(vsum);

    return sqrt(ret);
}
