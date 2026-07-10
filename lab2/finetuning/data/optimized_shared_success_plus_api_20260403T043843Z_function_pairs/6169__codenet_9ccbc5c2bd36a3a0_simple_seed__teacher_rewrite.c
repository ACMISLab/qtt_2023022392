/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6169
 * Dataset record id: teacher::codenet_9ccbc5c2bd36a3a0_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9ccbc5c2bd36a3a0_simple_seed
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
float simple_seed(float *a, int n, float G) {
    if (!a || n <= 0) return 0.0f;
    float minv = 1e30f;
    for (int i = 0; i < n; ++i) {
        float x = a[i];
        float sub = G - x;
        float y = x + (sub > 0.0f ? sub * 0.01f : 0.0f);
        a[i] = y;
        minv = y < minv ? y : minv;
    }
    return minv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_seed(float *a, int n, float G)
{
    if (!a || n <= 0) return 0.0f;

    const float kInitMin = 1e30f;
    const size_t nn = (size_t)n;

    size_t vl = __riscv_vsetvl_e32m1(nn);
    vfloat32m1_t vmin = __riscv_vfmv_v_f_f32m1(kInitMin, vl);
    vfloat32m1_t vG = __riscv_vfmv_v_f_f32m1(G, vl);

    size_t i = 0;
    for (; i + vl <= nn; i += vl) {
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vsub = __riscv_vfsub_vv_f32m1(vG, vx, vl);
        vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(vsub, 0.0f, vl);
        vfloat32m1_t vdelta = __riscv_vfmul_vf_f32m1(vsub, 0.01f, vl);
        vfloat32m1_t vy = __riscv_vfadd_vv_f32m1_m(mpos, vx, vdelta, vl);
        __riscv_vse32_v_f32m1(a + i, vy, vl);
        vmin = __riscv_vfmin_vv_f32m1(vmin, vy, vl);
    }

    float min_tail = kInitMin;
    for (; i < nn; ++i) {
        float x = a[i];
        float sub = G - x;
        float y = x + (sub > 0.0f ? sub * 0.01f : 0.0f);
        a[i] = y;
        if (y < min_tail) min_tail = y;
    }

    vfloat32m1_t vred = __riscv_vfmv_v_f_f32m1(kInitMin, vl);
    vfloat32m1_t vmin_red = __riscv_vfredmin_vs_f32m1_f32m1(vmin, vred, vl);
    float min_vec = __riscv_vfmv_f_s_f32m1_f32(vmin_red);
    return (min_tail < min_vec) ? min_tail : min_vec;
}
