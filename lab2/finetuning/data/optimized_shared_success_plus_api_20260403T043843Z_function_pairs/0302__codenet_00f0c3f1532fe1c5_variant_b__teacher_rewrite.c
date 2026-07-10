/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0302
 * Dataset record id: teacher::codenet_00f0c3f1532fe1c5_variant_b::grounded_direct_v1
 * sample_id: codenet_00f0c3f1532fe1c5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void prime_weighted_neighborhood(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) return;

    int limit = rows + cols + 1;
    int vis[limit + 1];

    for (int i = 0; i <= limit; ++i) vis[i] = 1;
    vis[0] = 0;
    vis[1] = 0;

    for (int i = 2; i * i <= limit; ++i) {
        if (vis[i]) {
            for (int j = i * i; j <= limit; j += i) vis[j] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long acc = 0;
            int weight_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;

                    int idx = rr + cc + 2;
                    int w = vis[idx] ? 3 : 1;
                    acc += (long long)src[rr][cc] * w;
                    weight_sum += w;
                }
            }

            dst[r][c] = (int)(acc / weight_sum);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_neighborhood(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) return;

    int limit = rows + cols + 1;
    int vis[limit + 1];

    for (int i = 0; i <= limit;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit + 1 - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)&vis[i], ones, vl);
        i += (int)vl;
    }

    vis[0] = 0;
    vis[1] = 0;

    for (int p = 2; p * p <= limit; ++p) {
        if (vis[p]) {
            for (int j = p * p; j <= limit; j += p) vis[j] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) continue;

            long long acc = 0;
            int weight_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;

                    int idx = rr + cc + 2;
                    int w = vis[idx] ? 3 : 1;
                    acc += (long long)src[rr][cc] * (long long)w;
                    weight_sum += w;
                }
            }

            dst[r][c] = (int)(acc / (long long)weight_sum);
        }
    }

    if (rows < 3 || cols < 3) return;

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);
            vint32m1_t vwsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    const int32_t *src_ptr = (const int32_t *)&src[rr][c + dc];
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_ptr, vl);

                    const int32_t *vis_ptr = (const int32_t *)&vis[rr + c + dc + 2];
                    vint32m1_t vvis = __riscv_vle32_v_i32m1(vis_ptr, vl);

                    vint32m1_t vw = __riscv_vsll_vx_i32m1(vvis, 1, vl);
                    vw = __riscv_vadd_vx_i32m1(vw, 1, vl);

                    vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vsrc, vw, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                    vwsum = __riscv_vadd_vv_i32m1(vwsum, vw, vl);
                }
            }

            vint64m2_t vwsum64 = __riscv_vwmul_vx_i64m2(vwsum, 1, vl);
            vint64m2_t vq = __riscv_vdiv_vv_i64m2(vacc, vwsum64, vl);
            vint32m1_t vout = __riscv_vnsra_wx_i32m1(vq, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vout, vl);
            c += (int)vl;
        }
    }
}
