/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0197
 * Dataset record id: seed_215_codenet_snippet_d827107bcb66b1f6
 * sample_id: seed_215_codenet_snippet_d827107bcb66b1f6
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
float seed_fn_215_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, const int *restrict order, int n) {
    float ans = 0.0f;
    for (int l = 0; l < n; ++l) {
        for (int r = l; r < n; ++r) {
            float rx1 = 0.0f;
            float ry1 = 0.0f;
            float rx2 = 0.0f;
            float ry2 = 0.0f;
            for (int k = 0; k < n; ++k) {
                int idx = order ? order[k] : k;
                float vx = (float)xs[idx];
                float vy = (float)ys[idx];
                if (l <= k && k <= r) {
                    rx1 += vx;
                    ry1 += vy;
                } else {
                    rx2 += vx;
                    ry2 += vy;
                }
            }
            float v1 = rx1 * rx1 + ry1 * ry1;
            float v2 = rx2 * rx2 + ry2 * ry2;
            if (v1 > ans) ans = v1;
            if (v2 > ans) ans = v2;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_215_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, const int *restrict order, int n) {
    if (n <= 0) return 0.0f;
    const size_t nn = (size_t)n;

    float px[nn + 1];
    float py[nn + 1];
    px[0] = 0.0f;
    py[0] = 0.0f;
    for (size_t k = 0; k < nn; ++k) {
        const int idx = order ? order[k] : (int)k;
        px[k + 1] = px[k] + (float)xs[idx];
        py[k + 1] = py[k] + (float)ys[idx];
    }

    const float total_x = px[nn];
    const float total_y = py[nn];

    float ans = 0.0f;
    const size_t vlmax = __riscv_vsetvl_e32m4(nn);
    const vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    for (size_t l = 0; l < nn; ++l) {
        const float base_x = px[l];
        const float base_y = py[l];
        size_t p = l + 1;
        const size_t end = nn;

        vfloat32m4_t vmaxv = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        while (p <= end) {
            const size_t vl = __riscv_vsetvl_e32m4(end - p + 1);

            vfloat32m4_t vx = __riscv_vle32_v_f32m4(px + p, vl);
            vfloat32m4_t vy = __riscv_vle32_v_f32m4(py + p, vl);
            vx = __riscv_vfsub_vf_f32m4(vx, base_x, vl);
            vy = __riscv_vfsub_vf_f32m4(vy, base_y, vl);

            vfloat32m4_t v1 = __riscv_vfmul_vv_f32m4(vx, vx, vl);
            v1 = __riscv_vfmacc_vv_f32m4(v1, vy, vy, vl);

            vfloat32m4_t cx = __riscv_vfrsub_vf_f32m4(vx, total_x, vl);
            vfloat32m4_t cy = __riscv_vfrsub_vf_f32m4(vy, total_y, vl);
            vfloat32m4_t v2 = __riscv_vfmul_vv_f32m4(cx, cx, vl);
            v2 = __riscv_vfmacc_vv_f32m4(v2, cy, cy, vl);

            vfloat32m4_t v = __riscv_vfmax_vv_f32m4(v1, v2, vl);
            vmaxv = __riscv_vfmax_vv_f32m4(vmaxv, v, vl);

            p += vl;
        }

        const vfloat32m1_t vred = __riscv_vfredmax_vs_f32m4_f32m1(vmaxv, v0, vlmax);
        const float best = __riscv_vfmv_f_s_f32m1_f32(vred);
        if (best > ans) ans = best;
    }

    return ans;
}
