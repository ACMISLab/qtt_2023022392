/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0232
 * Dataset record id: seed_250_codenet_snippet_c595dece7541efad
 * sample_id: seed_250_codenet_snippet_c595dece7541efad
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
double seed_fn_250_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, const int *restrict Perm, int N, int rounds) {
    double best_loop = 0.0;
    for (int t = 0; t < rounds; ++t) {
        int base = t * N;
        double loop = 0.0;
        for (int i = 0; i + 1 < N; ++i) {
            int from_index = Perm[base + i];
            int to_index = Perm[base + i + 1];
            float from_x = (float)px[from_index];
            float from_y = (float)py[from_index];
            float to_x = (float)px[to_index];
            float to_y = (float)py[to_index];
            float dx = from_x - to_x;
            float dy = from_y - to_y;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 3; ++k) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            loop += (double)r;
        }
        if (N > 1) {
            int last = Perm[base + N - 1];
            int first = Perm[base];
            float last_x = (float)px[last];
            float last_y = (float)py[last];
            float first_x = (float)px[first];
            float first_y = (float)py[first];
            float dx = last_x - first_x;
            float dy = last_y - first_y;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 3; ++k) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            loop += (double)r;
        }
        if (loop > best_loop) {
            best_loop = loop;
        }
    }
    return best_loop;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_250_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, const int *restrict Perm, int N, int rounds) {
    if (N <= 1 || rounds <= 0) return 0.0;

    const uint32_t *P = (const uint32_t *)Perm;
    const int edges = N - 1;
    double best_loop = 0.0;

    for (int t = 0; t < rounds; ++t) {
        const uint32_t *row = P + (ptrdiff_t)t * (ptrdiff_t)N;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)edges);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        int i = 0;
        while (i < edges) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(edges - i));

            vuint32m1_t vfrom = __riscv_vle32_v_u32m1(row + i, vl);
            vuint32m1_t vto = __riscv_vle32_v_u32m1(row + i + 1, vl);

            vuint32m1_t offfrom = __riscv_vsll_vx_u32m1(vfrom, 1, vl);
            vuint32m1_t offto = __riscv_vsll_vx_u32m1(vto, 1, vl);

            vfloat16mf2_t fx16 = __riscv_vluxei32_v_f16mf2(px, offfrom, vl);
            vfloat16mf2_t fy16 = __riscv_vluxei32_v_f16mf2(py, offfrom, vl);
            vfloat16mf2_t tx16 = __riscv_vluxei32_v_f16mf2(px, offto, vl);
            vfloat16mf2_t ty16 = __riscv_vluxei32_v_f16mf2(py, offto, vl);

            vfloat32m1_t fx = __riscv_vfwcvt_f_f_v_f32m1(fx16, vl);
            vfloat32m1_t fy = __riscv_vfwcvt_f_f_v_f32m1(fy16, vl);
            vfloat32m1_t tx = __riscv_vfwcvt_f_f_v_f32m1(tx16, vl);
            vfloat32m1_t ty = __riscv_vfwcvt_f_f_v_f32m1(ty16, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(fx, tx, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(fy, ty, vl);

            vfloat32m1_t s = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            s = __riscv_vfmacc_vv_f32m1(s, dy, dy, vl);

            vfloat32m1_t r = __riscv_vfmax_vf_f32m1(s, 0.0f, vl);
            for (int k = 0; k < 3; ++k) {
                vfloat32m1_t denom = __riscv_vfadd_vf_f32m1(r, 1.0e-12f, vl);
                vfloat32m1_t q = __riscv_vfdiv_vv_f32m1(s, denom, vl);
                vfloat32m1_t rq = __riscv_vfadd_vv_f32m1(r, q, vl);
                r = __riscv_vfmul_vf_f32m1(rq, 0.5f, vl);
            }

            vfloat64m2_t r64 = __riscv_vfwcvt_f_f_v_f64m2(r, vl);
            vl = __riscv_vsetvl_e64m2(vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, r64, vl);

            i += (int)vl;
        }

        vfloat64m1_t red = __riscv_vfredosum_vs_f64m2_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
        double loop = __riscv_vfmv_f_s_f64m1_f64(red);

        const uint32_t last = row[N - 1];
        const uint32_t first = row[0];
        const float last_x = (float)px[last];
        const float last_y = (float)py[last];
        const float first_x = (float)px[first];
        const float first_y = (float)py[first];

        float dx = last_x - first_x;
        float dy = last_y - first_y;
        float s = dx * dx + dy * dy;
        float r = s > 0.0f ? s : 0.0f;
        for (int k = 0; k < 3; ++k) {
            r = 0.5f * (r + s / (r + 1.0e-12f));
        }
        loop += (double)r;

        if (loop > best_loop) {
            best_loop = loop;
        }
    }

    return best_loop;
}
