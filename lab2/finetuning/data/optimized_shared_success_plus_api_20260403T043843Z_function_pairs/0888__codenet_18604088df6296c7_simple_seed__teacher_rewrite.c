/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0888
 * Dataset record id: teacher::codenet_18604088df6296c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_18604088df6296c7_simple_seed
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
float minkowski_infinite(const float *restrict x, const float *restrict y, int n) {
    float max = -1.0f;
    for (int i = 0; i < n; ++i) {
        float d = x[i] - y[i];
        d = (d < 0.0f) ? -d : d;
        max = (d > max) ? d : max;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float minkowski_infinite(const float *restrict x, const float *restrict y, int n)
{
    float max = -1.0f;
    if (n <= 0) {
        return max;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vmaxv = __riscv_vfmv_v_f_f32m1(-1.0f, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vfloat32m1_t vdiff = __riscv_vfadd_vv_f32m1(vx, __riscv_vfmul_vf_f32m1(vy, -1.0f, vl), vl);

        vbool32_t mneg = __riscv_vmflt_vf_f32m1_b32(vdiff, 0.0f, vl);
        vfloat32m1_t vneg = __riscv_vfmul_vf_f32m1(vdiff, -1.0f, vl);
        vfloat32m1_t vabs = __riscv_vmerge_vvm_f32m1(vdiff, vneg, mneg, vl);

        vmaxv = __riscv_vfmax_vv_f32m1_tu(vmaxv, vmaxv, vabs, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(-1.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmaxv, vinit, vlmax);

    float tmp;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_f32m1(&tmp, vred, vl1);
    return tmp;
}
