/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0238
 * Dataset record id: seed_256_codenet_snippet_5032194c0ba06d78
 * sample_id: seed_256_codenet_snippet_5032194c0ba06d78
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
float seed_fn_256_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, int *restrict used, int n, int start) {
    float cur = 0.0f;
    if (n <= 0) {
        return 0.0f;
    }
    for (int i = 0; i < n; ++i) {
        used[i] = 0;
    }
    int last = start;
    if (last < 0) {
        last = 0;
    }
    if (last >= n) {
        last = n - 1;
    }
    used[last] = 1;
    for (int step = 1; step < n; ++step) {
        int f = 0;
        for (int i = 0; i < n; ++i) {
            if (used[i] == 0) {
                float xi = (float)x[i];
                float yi = (float)y[i];
                float xl = (float)x[last];
                float yl = (float)y[last];
                float dx = xi - xl;
                float dy = yi - yl;
                float d2 = dx * dx + dy * dy;
                float d = (d2 > 0.0f) ? d2 : 0.0f;
                for (int it = 0; it < 3 && d > 0.0f; ++it) {
                    d = 0.5f * (d + d2 / d);
                }
                cur += d;
                used[i] = 1;
                last = i;
                f = 1;
                break;
            }
        }
        if (!f) {
            break;
        }
    }
    return cur;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_256_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, int *restrict used, int n, int start) {
    if (n <= 0) {
        return 0.0f;
    }

    size_t u = 0;
    while (u < (size_t)n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)n - u);
        vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
        __riscv_vse32_v_i32m4(used + u, vone, vl);
        u += vl;
    }

    if (n <= 1) {
        return 0.0f;
    }

    int s = start;
    if (s < 0) {
        s = 0;
    }
    if (s >= n) {
        s = n - 1;
    }

    const size_t edges = (size_t)(n - 1);
    const size_t vlmax = __riscv_vsetvl_e16m1(edges);
    vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
    for (size_t i = 0; i < edges; i += vlmax) {
        size_t vl = edges - i;
        if (vl > vlmax) {
            vl = vlmax;
        }

        vfloat16m1_t x0h = __riscv_vle16_v_f16m1(x + i, vl);
        vfloat16m1_t x1h = __riscv_vle16_v_f16m1(x + i + 1, vl);
        vfloat16m1_t y0h = __riscv_vle16_v_f16m1(y + i, vl);
        vfloat16m1_t y1h = __riscv_vle16_v_f16m1(y + i + 1, vl);

        vfloat32m2_t x0 = __riscv_vfwcvt_f_f_v_f32m2(x0h, vl);
        vfloat32m2_t x1 = __riscv_vfwcvt_f_f_v_f32m2(x1h, vl);
        vfloat32m2_t y0 = __riscv_vfwcvt_f_f_v_f32m2(y0h, vl);
        vfloat32m2_t y1 = __riscv_vfwcvt_f_f_v_f32m2(y1h, vl);

        vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(x1, x0, vl);
        vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(y1, y0, vl);

        vfloat32m2_t d2 = __riscv_vfmul_vv_f32m2(dx, dx, vl);
        d2 = __riscv_vfmacc_vv_f32m2(d2, dy, dy, vl);

        vfloat32m2_t d = d2;
        for (int it = 0; it < 3; ++it) {
            vfloat32m2_t d_safe = __riscv_vfmax_vf_f32m2(d, 1.0e-30f, vl);
            vfloat32m2_t t = __riscv_vfdiv_vv_f32m2(d2, d_safe, vl);
            vfloat32m2_t sum = __riscv_vfadd_vv_f32m2(d, t, vl);
            d = __riscv_vfmul_vf_f32m2(sum, 0.5f, vl);
        }

        vacc = __riscv_vfadd_vv_f32m2(vacc, d, vl);
    }

    vfloat32m1_t red0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m2_f32m1(vacc, red0, vlmax);
    float cur = __riscv_vfmv_f_s_f32m1_f32(red);

    if (s > 0) {
        {
            float xi = (float)x[s];
            float yi = (float)y[s];
            float xj = (float)x[0];
            float yj = (float)y[0];
            float dx = xi - xj;
            float dy = yi - yj;
            float d2 = dx * dx + dy * dy;
            float d = (d2 > 0.0f) ? d2 : 0.0f;
            for (int it = 0; it < 3 && d > 0.0f; ++it) {
                d = 0.5f * (d + d2 / d);
            }
            cur += d;
        }

        {
            float xi = (float)x[s - 1];
            float yi = (float)y[s - 1];
            float xj = (float)x[s];
            float yj = (float)y[s];
            float dx = xi - xj;
            float dy = yi - yj;
            float d2 = dx * dx + dy * dy;
            float d = (d2 > 0.0f) ? d2 : 0.0f;
            for (int it = 0; it < 3 && d > 0.0f; ++it) {
                d = 0.5f * (d + d2 / d);
            }
            cur -= d;
        }

        if (s < n - 1) {
            {
                float xi = (float)x[s];
                float yi = (float)y[s];
                float xj = (float)x[s + 1];
                float yj = (float)y[s + 1];
                float dx = xi - xj;
                float dy = yi - yj;
                float d2 = dx * dx + dy * dy;
                float d = (d2 > 0.0f) ? d2 : 0.0f;
                for (int it = 0; it < 3 && d > 0.0f; ++it) {
                    d = 0.5f * (d + d2 / d);
                }
                cur -= d;
            }

            {
                float xi = (float)x[s - 1];
                float yi = (float)y[s - 1];
                float xj = (float)x[s + 1];
                float yj = (float)y[s + 1];
                float dx = xi - xj;
                float dy = yi - yj;
                float d2 = dx * dx + dy * dy;
                float d = (d2 > 0.0f) ? d2 : 0.0f;
                for (int it = 0; it < 3 && d > 0.0f; ++it) {
                    d = 0.5f * (d + d2 / d);
                }
                cur += d;
            }
        }
    }

    return cur;
}
