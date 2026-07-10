/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0194
 * Dataset record id: seed_212_codenet_snippet_6854405344b814c4
 * sample_id: seed_212_codenet_snippet_6854405344b814c4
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
float seed_fn_212_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    float ans = 0.0f;
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n + i; ++j) {
            float nx = 0.0f;
            float ny = 0.0f;
            for (int k = i; k <= j; ++k) {
                int idx = k % n;
                float vx = (float)xs[idx];
                float vy = (float)ys[idx];
                nx += vx;
                ny += vy;
            }
            float v = nx * nx + ny * ny;
            if (v > ans) ans = v;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_212_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    if (n <= 0) return 0.0f;
    const size_t nn = (size_t)n;

    float px[2 * nn + 1];
    float py[2 * nn + 1];
    px[0] = 0.0f;
    py[0] = 0.0f;
    for (size_t t = 0; t < 2 * nn; ++t) {
        const size_t src = (t < nn) ? t : (t - nn);
        px[t + 1] = px[t] + (float)xs[src];
        py[t + 1] = py[t] + (float)ys[src];
    }

    float ans = 0.0f;
    const size_t vlmax = __riscv_vsetvl_e32m4(nn);
    const vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    for (size_t i = 0; i < nn; ++i) {
        const float base_x = px[i];
        const float base_y = py[i];
        size_t p = i + 1;
        const size_t end = i + nn;

        vfloat32m4_t vmaxv = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        while (p <= end) {
            const size_t vl = __riscv_vsetvl_e32m4(end - p + 1);

            vfloat32m4_t vx = __riscv_vle32_v_f32m4(px + p, vl);
            vfloat32m4_t vy = __riscv_vle32_v_f32m4(py + p, vl);
            vx = __riscv_vfsub_vf_f32m4(vx, base_x, vl);
            vy = __riscv_vfsub_vf_f32m4(vy, base_y, vl);

            vfloat32m4_t v = __riscv_vfmul_vv_f32m4(vx, vx, vl);
            v = __riscv_vfmacc_vv_f32m4(v, vy, vy, vl);
            vmaxv = __riscv_vfmax_vv_f32m4(vmaxv, v, vl);

            p += vl;
        }

        const vfloat32m1_t vred = __riscv_vfredmax_vs_f32m4_f32m1(vmaxv, v0, vlmax);
        const float best = __riscv_vfmv_f_s_f32m1_f32(vred);
        if (best > ans) ans = best;
    }

    return ans;
}
