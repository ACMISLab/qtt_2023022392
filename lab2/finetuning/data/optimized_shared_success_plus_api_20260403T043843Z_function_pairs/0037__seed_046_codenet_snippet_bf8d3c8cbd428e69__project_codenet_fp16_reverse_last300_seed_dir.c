/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0037
 * Dataset record id: seed_046_codenet_snippet_bf8d3c8cbd428e69
 * sample_id: seed_046_codenet_snippet_bf8d3c8cbd428e69
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
float seed_fn_046_codenet_snip(
    int n,
    const int *restrict t,
    const float *restrict v,
    const _Float16 *restrict x_in
) {
    float x = (float)x_in[0];
    float retV = 1.0e30f;
    float currentT = 0.0f;
    for (int i = 0; i <= n + 1; i++) {
        float ti = (float)t[i];
        float vi = v[i];
        float cand;
        if (x <= currentT) {
            cand = vi + currentT - x;
        } else if (currentT <= x && x <= currentT + ti) {
            cand = vi;
        } else {
            cand = vi + x - currentT - ti;
        }
        if (cand < retV) {
            retV = cand;
        }
        currentT += ti;
    }
    if (x >= currentT) {
        retV = 0.0f;
    }
    return retV;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_046_codenet_snip(
    int n,
    const int *restrict t,
    const float *restrict v,
    const _Float16 *restrict x_in
) {
    float x = (float)x_in[0];
    int count = n + 2;
    if (count <= 0) {
        return (x >= 0.0f) ? 0.0f : 1.0e30f;
    }

    float currentT = 0.0f;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vfloat32m1_t vbest = __riscv_vfmv_v_f_f32m1(1.0e30f, vlmax);
    vfloat32m1_t vx = __riscv_vfmv_v_f_f32m1(x, vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vti_i = __riscv_vle32_v_i32m1(&t[i], vl);
        vfloat32m1_t vti = __riscv_vfcvt_f_x_v_f32m1(vti_i, vl);
        vfloat32m1_t vvi = __riscv_vle32_v_f32m1(&v[i], vl);

        vfloat32m1_t vscan = vti;
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vfloat32m1_t vshift = __riscv_vslideup_vx_f32m1(vzero, vscan, offset, vl);
            vscan = __riscv_vfadd_vv_f32m1(vscan, vshift, vl);
        }
        vfloat32m1_t vexcl = __riscv_vfsub_vv_f32m1(vscan, vti, vl);

        vfloat32m1_t vcur =
            __riscv_vfadd_vv_f32m1(__riscv_vfmv_v_f_f32m1(currentT, vl), vexcl, vl);

        vfloat32m1_t vdist1 = __riscv_vfsub_vv_f32m1(vcur, vx, vl);
        vfloat32m1_t vdist2 = __riscv_vfsub_vv_f32m1(vx, vcur, vl);
        vdist2 = __riscv_vfsub_vv_f32m1(vdist2, vti, vl);

        vfloat32m1_t vdist = __riscv_vfmax_vv_f32m1(vdist1, vdist2, vl);
        vdist = __riscv_vfmax_vv_f32m1(vdist, vzero, vl);

        vbest = __riscv_vfmin_vv_f32m1(vbest, __riscv_vfadd_vv_f32m1(vvi, vdist, vl), vl);

        vfloat32m1_t vlast = __riscv_vslidedown_vx_f32m1(vscan, vl - 1, vl);
        currentT += __riscv_vfmv_f_s_f32m1_f32(vlast);
        i += (int)vl;
    }

    vfloat32m1_t vred =
        __riscv_vfredmin_vs_f32m1_f32m1(vbest, __riscv_vfmv_v_f_f32m1(1.0e30f, vlmax), vlmax);
    float retV = __riscv_vfmv_f_s_f32m1_f32(vred);
    if (x >= currentT) {
        retV = 0.0f;
    }
    return retV;
}
