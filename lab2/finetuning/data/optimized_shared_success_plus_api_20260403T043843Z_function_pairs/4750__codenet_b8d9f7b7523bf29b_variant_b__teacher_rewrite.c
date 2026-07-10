/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4750
 * Dataset record id: teacher::codenet_b8d9f7b7523bf29b_variant_b::grounded_direct_v1
 * sample_id: codenet_b8d9f7b7523bf29b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void transform_phi_neighborhood(int rows, int cols, const unsigned int in[rows][cols], unsigned int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            unsigned int x = in[r][c];
            unsigned int phi = x;

            if (x != 0U) {
                for (unsigned int p = 2U; (unsigned long long)p * (unsigned long long)p <= x; ++p) {
                    if (x % p == 0U) {
                        while (x % p == 0U) {
                            x /= p;
                        }
                        phi -= phi / p;
                    }
                }
                if (x > 1U) {
                    phi -= phi / x;
                }
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            unsigned long long neighbor_sum = 0ULL;
            unsigned int neighbor_count = 0U;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    neighbor_sum += in[rr][cc];
                    ++neighbor_count;
                }
            }

            out[r][c] = phi + (unsigned int)(neighbor_sum / neighbor_count);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void transform_phi_neighborhood(int rows, int cols, const unsigned int in[rows][cols], unsigned int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            unsigned int x = in[r][c];
            unsigned int phi = x;

            if (x != 0U) {
                for (unsigned int p = 2U; (unsigned long long)p * (unsigned long long)p <= (unsigned long long)x; ++p) {
                    if (x % p == 0U) {
                        while (x % p == 0U) {
                            x /= p;
                        }
                        phi -= phi / p;
                    }
                }
                if (x > 1U) {
                    phi -= phi / x;
                }
            }

            out[r][c] = phi;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                continue;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            unsigned long long neighbor_sum = 0ULL;
            unsigned int neighbor_count = 0U;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    neighbor_sum += (unsigned long long)in[rr][cc];
                    ++neighbor_count;
                }
            }

            out[r][c] += (unsigned int)(neighbor_sum / (unsigned long long)neighbor_count);
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                const uint32_t *rm1 = (const uint32_t *)&in[r - 1][c - 1];
                const uint32_t *r0 = (const uint32_t *)&in[r + 0][c - 1];
                const uint32_t *rp1 = (const uint32_t *)&in[r + 1][c - 1];

                vuint32m1_t a00 = __riscv_vle32_v_u32m1(rm1 + 0, vl);
                vuint32m1_t a01 = __riscv_vle32_v_u32m1(rm1 + 1, vl);
                vuint32m1_t a02 = __riscv_vle32_v_u32m1(rm1 + 2, vl);
                vuint32m1_t b00 = __riscv_vle32_v_u32m1(r0 + 0, vl);
                vuint32m1_t b01 = __riscv_vle32_v_u32m1(r0 + 1, vl);
                vuint32m1_t b02 = __riscv_vle32_v_u32m1(r0 + 2, vl);
                vuint32m1_t c00 = __riscv_vle32_v_u32m1(rp1 + 0, vl);
                vuint32m1_t c01 = __riscv_vle32_v_u32m1(rp1 + 1, vl);
                vuint32m1_t c02 = __riscv_vle32_v_u32m1(rp1 + 2, vl);

                vuint64m2_t vsum = __riscv_vwaddu_vx_u64m2(a00, 0, vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(a01, 0, vl), vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(a02, 0, vl), vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(b00, 0, vl), vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(b01, 0, vl), vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(b02, 0, vl), vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(c00, 0, vl), vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(c01, 0, vl), vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, __riscv_vwaddu_vx_u64m2(c02, 0, vl), vl);

                vuint64m2_t vavg64 = __riscv_vdivu_vx_u64m2(vsum, 9, vl);
                vuint32m1_t vavg = __riscv_vnsrl_wx_u32m1(vavg64, 0, vl);

                uint32_t *out_row = (uint32_t *)&out[r][c];
                vuint32m1_t vphi = __riscv_vle32_v_u32m1(out_row, vl);
                vuint32m1_t vres = __riscv_vadd_vv_u32m1(vphi, vavg, vl);
                __riscv_vse32_v_u32m1(out_row, vres, vl);

                c += (int)vl;
            }
        }
    }
}
