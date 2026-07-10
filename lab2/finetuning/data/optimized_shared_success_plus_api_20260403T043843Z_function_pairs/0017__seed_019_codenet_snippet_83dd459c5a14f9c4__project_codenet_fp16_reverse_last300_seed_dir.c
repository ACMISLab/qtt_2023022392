/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0017
 * Dataset record id: seed_019_codenet_snippet_83dd459c5a14f9c4
 * sample_id: seed_019_codenet_snippet_83dd459c5a14f9c4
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
void seed_fn_019_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, int n, float *restrict out)
{
    float vmax2 = 0.0f;
    for (int i = 0; i < n; ++i) {
        float xi = (float)px[i];
        float yi = (float)py[i];
        for (int j = 0; j < n; ++j) {
            float xj = (float)px[j];
            float yj = (float)py[j];
            float dx = xi - xj;
            float dy = yi - yj;
            float d2 = dx * dx + dy * dy;
            if (d2 > vmax2) {
                vmax2 = d2;
            }
        }
    }
    float vmax = 0.0f;
    if (vmax2 > 0.0f) {
        float x = vmax2 > 1.0f ? vmax2 : 1.0f;
        for (int it = 0; it < 10; ++it) {
            x = 0.5f * (x + vmax2 / x);
        }
        vmax = x;
    }
    out[0] = vmax;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_019_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, int n, float *restrict out)
{
    if (n <= 0) {
        out[0] = 0.0f;
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vmax_vec = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < n; ++i) {
        float xi = (float)px[i];
        float yi = (float)py[i];

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e16mf2((size_t)(n - j));

            vfloat16mf2_t xh = __riscv_vle16_v_f16mf2(px + j, vl);
            vfloat16mf2_t yh = __riscv_vle16_v_f16mf2(py + j, vl);
            vfloat32m1_t vx = __riscv_vfwcvt_f_f_v_f32m1(xh, vl);
            vfloat32m1_t vy = __riscv_vfwcvt_f_f_v_f32m1(yh, vl);

            vfloat32m1_t vxi = __riscv_vfmv_v_f_f32m1(xi, vl);
            vfloat32m1_t vyi = __riscv_vfmv_v_f_f32m1(yi, vl);
            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(vxi, vx, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(vyi, vy, vl);

            vfloat32m1_t dx2 = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            vfloat32m1_t dy2 = __riscv_vfmul_vv_f32m1(dy, dy, vl);
            vfloat32m1_t d2 = __riscv_vfadd_vv_f32m1(dx2, dy2, vl);

            vbool32_t mgt = __riscv_vmfgt_vv_f32m1_b32(d2, vmax_vec, vl);
            vmax_vec = __riscv_vmerge_vvm_f32m1(vmax_vec, d2, mgt, vl);

            j += (int)vl;
        }
    }

    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax_vec, vinit, vlmax);
    float vmax2 = __riscv_vfmv_f_s_f32m1_f32(vred);

    float vmax = 0.0f;
    if (vmax2 > 0.0f) {
        float x = vmax2 > 1.0f ? vmax2 : 1.0f;
        for (int it = 0; it < 10; ++it) {
            x = 0.5f * (x + vmax2 / x);
        }
        vmax = x;
    }
    out[0] = vmax;
}
