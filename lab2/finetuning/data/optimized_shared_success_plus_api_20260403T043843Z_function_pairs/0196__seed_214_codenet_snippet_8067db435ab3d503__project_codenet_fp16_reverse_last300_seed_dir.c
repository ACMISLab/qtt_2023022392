/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0196
 * Dataset record id: seed_214_codenet_snippet_8067db435ab3d503
 * sample_id: seed_214_codenet_snippet_8067db435ab3d503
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
float seed_fn_214_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    int R = 0;
    float currx = 0.0f;
    float curry = 0.0f;
    float best_sq = 0.0f;
    for (int L = 0; L < n; ++L) {
        if (L > R) {
            R = L;
            currx = 0.0f;
            curry = 0.0f;
        }
        while (R < L + n) {
            int idx = R % n;
            float ax = (float)xs[idx];
            float ay = (float)ys[idx];
            float oldn = currx * currx + curry * curry;
            float nx = currx + ax;
            float ny = curry + ay;
            float newn = nx * nx + ny * ny;
            if (newn >= oldn) {
                currx = nx;
                curry = ny;
                ++R;
            } else {
                break;
            }
        }
        float cur = currx * currx + curry * curry;
        if (cur > best_sq) best_sq = cur;
        int li = L % n;
        currx -= (float)xs[li];
        curry -= (float)ys[li];
    }
    if (best_sq <= 0.0f) return 0.0f;
    float r = best_sq;
    for (int t = 0; t < 6; ++t) {
        r = 0.5f * (r + best_sq / r);
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_214_codenet_snip(const _Float16 *restrict xs, const _Float16 *restrict ys, int n) {
    if (n <= 0) return 0.0f;
    const size_t nn = (size_t)n;

    float x2[2 * nn];
    float y2[2 * nn];
    size_t i = 0;
    while (i < nn) {
        const size_t vl = __riscv_vsetvl_e16m2(nn - i);
        vfloat16m2_t vxh = __riscv_vle16_v_f16m2(xs + i, vl);
        vfloat16m2_t vyh = __riscv_vle16_v_f16m2(ys + i, vl);
        vfloat32m4_t vx = __riscv_vfwcvt_f_f_v_f32m4(vxh, vl);
        vfloat32m4_t vy = __riscv_vfwcvt_f_f_v_f32m4(vyh, vl);
        __riscv_vse32_v_f32m4(x2 + i, vx, vl);
        __riscv_vse32_v_f32m4(y2 + i, vy, vl);
        __riscv_vse32_v_f32m4(x2 + nn + i, vx, vl);
        __riscv_vse32_v_f32m4(y2 + nn + i, vy, vl);
        i += vl;
    }

    const size_t vl2 = __riscv_vsetvl_e32m1(2);
    const vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    size_t R = 0;
    vfloat32m1_t v_curr = __riscv_vfmv_v_f_f32m1(0.0f, vl2);
    float curr_norm = 0.0f;
    float best_sq = 0.0f;

    for (size_t L = 0; L < nn; ++L) {
        if (L > R) {
            R = L;
            v_curr = __riscv_vfmv_v_f_f32m1(0.0f, vl2);
            curr_norm = 0.0f;
        }
        while (R < L + nn) {
            const float ax = x2[R];
            const float ay = y2[R];
            vfloat32m1_t v_a = __riscv_vfmv_v_f_f32m1(ax, vl2);
            v_a = __riscv_vfslide1down_vf_f32m1(v_a, ay, vl2);

            const vfloat32m1_t v_next = __riscv_vfadd_vv_f32m1(v_curr, v_a, vl2);
            vfloat32m1_t v_sq = __riscv_vfmul_vv_f32m1(v_next, v_next, vl2);
            const vfloat32m1_t v_sum = __riscv_vfredusum_vs_f32m1_f32m1(v_sq, v0, vl2);
            const float new_norm = __riscv_vfmv_f_s_f32m1_f32(v_sum);

            if (new_norm >= curr_norm) {
                v_curr = v_next;
                curr_norm = new_norm;
                ++R;
            } else {
                break;
            }
        }

        if (curr_norm > best_sq) best_sq = curr_norm;

        const float sx = x2[L];
        const float sy = y2[L];
        vfloat32m1_t v_s = __riscv_vfmv_v_f_f32m1(sx, vl2);
        v_s = __riscv_vfslide1down_vf_f32m1(v_s, sy, vl2);
        v_curr = __riscv_vfsub_vv_f32m1(v_curr, v_s, vl2);

        vfloat32m1_t v_sq = __riscv_vfmul_vv_f32m1(v_curr, v_curr, vl2);
        const vfloat32m1_t v_sum = __riscv_vfredusum_vs_f32m1_f32m1(v_sq, v0, vl2);
        curr_norm = __riscv_vfmv_f_s_f32m1_f32(v_sum);
    }

    if (best_sq <= 0.0f) return 0.0f;
    float r = best_sq;
    for (int t = 0; t < 6; ++t) {
        r = 0.5f * (r + best_sq / r);
    }
    return r;
}
