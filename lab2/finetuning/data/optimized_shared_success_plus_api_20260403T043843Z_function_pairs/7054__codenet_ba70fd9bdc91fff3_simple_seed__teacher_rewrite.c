/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7054
 * Dataset record id: teacher::codenet_ba70fd9bdc91fff3_simple_seed::grounded_direct_v1
 * sample_id: codenet_ba70fd9bdc91fff3_simple_seed
 * split: val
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
double simple_seed(const float *in, float *out, int n, float scale) {
    int i = 0;
    double acc = 0.0;
    while (i < n) {
        float v = in[i];
        float y = v * scale;
        out[i] = y;
        acc += (double)(y < 0.0f ? -y : y);
        i++;
    }
    return n > 0 ? acc / (double)n : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const float *in, float *out, int n, float scale)
{
    if (n <= 0) {
        return 0.0;
    }

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vy = __riscv_vfmul_vf_f32m1(vx, scale, vl);
        __riscv_vse32_v_f32m1(out + i, vy, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vy, vl);
        vfloat64m2_t vabs64 = __riscv_vfwcvt_f_f_v_f64m2(vabs, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, vabs64, vl);
        i += (int)vl;
    }

    vfloat64m1_t vinit = __riscv_vfmv_s_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m2_f64m1(vacc, vinit, vlmax);
    double acc = (double)__riscv_vfmv_f_s_f64m1_f64(vred);
    return acc / (double)n;
}
