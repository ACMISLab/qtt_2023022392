/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5242
 * Dataset record id: teacher::codenet_cf8ff61c25a5f9fb_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf8ff61c25a5f9fb_simple_seed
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
float max_abs_diff_masked(const float *v1, const float *v2, int n, int p) {
    float ret = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = v1[i] - v2[i];
        d = d < 0.0f ? -d : d;
        float val = ((p == -1) || (i == p)) ? d : 0.0f;
        ret = ret > val ? ret : val;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float max_abs_diff_masked(const float *v1, const float *v2, int n, int p)
{
    if (n <= 0) {
        return 0.0f;
    }

    if (p != -1) {
        if (p < 0 || p >= n) return 0.0f;
        float d = v1[p] - v2[p];
        return d < 0.0f ? -d : d;
    }

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(0.0f, vl0);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t a = __riscv_vle32_v_f32m1(v1 + i, vl);
        vfloat32m1_t b = __riscv_vle32_v_f32m1(v2 + i, vl);
        vfloat32m1_t dvec = __riscv_vfsub_vv_f32m1(a, b, vl);
        vfloat32m1_t dabs = __riscv_vfabs_v_f32m1(dvec, vl);
        vmax = __riscv_vfmax_vv_f32m1(vmax, dabs, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl0);
    vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vzero, vl0);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
}
