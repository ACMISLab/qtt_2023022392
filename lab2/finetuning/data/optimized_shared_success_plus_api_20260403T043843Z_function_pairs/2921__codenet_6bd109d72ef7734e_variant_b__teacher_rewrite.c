/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2921
 * Dataset record id: teacher::codenet_6bd109d72ef7734e_variant_b::grounded_direct_v1
 * sample_id: codenet_6bd109d72ef7734e_variant_b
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
void smooth_matrix_blockwise(int rows, int cols,
                             const int src[rows][cols],
                             int dst[rows][cols],
                             int block_h, int block_w, int radius) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || radius < 0) {
        return;
    }

    int rb = 0;
    while (rb < rows) {
        int re = rb + block_h;
        if (re > rows) {
            re = rows;
        }

        int cb = 0;
        while (cb < cols) {
            int ce = cb + block_w;
            if (ce > cols) {
                ce = cols;
            }

            for (int r = rb; r < re; ++r) {
                for (int c = cb; c < ce; ++c) {
                    long long acc = 0;
                    int wsum = 0;

                    int rr = r - radius;
                    while (rr <= r + radius) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - radius;
                            while (cc <= c + radius) {
                                if (cc >= 0 && cc < cols) {
                                    int dr = rr - r;
                                    int dc = cc - c;
                                    if (dr < 0) dr = -dr;
                                    if (dc < 0) dc = -dc;

                                    int w = (dr + dc <= radius / 2) ? 2 : 1;
                                    acc += (long long)src[rr][cc] * w;
                                    wsum += w;
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    dst[r][c] = (wsum > 0) ? (int)(acc / wsum) : src[r][c];
                }
            }

            cb = ce;
        }

        rb = re;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_blockwise(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int block_h, int block_w, int radius)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || radius < 0) {
        return;
    }

    const int radius_half = radius >> 1;

    for (int rb = 0; rb < rows; rb += block_h) {
        int re = rb + block_h;
        if (re > rows) {
            re = rows;
        }

        for (int cb = 0; cb < cols; cb += block_w) {
            int ce = cb + block_w;
            if (ce > cols) {
                ce = cols;
            }

            for (int r = rb; r < re; ++r) {
                int rr_start = r - radius;
                if (rr_start < 0) {
                    rr_start = 0;
                }
                int rr_end = r + radius;
                if (rr_end >= rows) {
                    rr_end = rows - 1;
                }

                for (int c = cb; c < ce; ++c) {
                    long long acc = 0;
                    int wsum = 0;

                    int left = c - radius;
                    if (left < 0) {
                        left = 0;
                    }
                    int right = c + radius;
                    if (right >= cols) {
                        right = cols - 1;
                    }
                    const int span = right - left + 1;

                    for (int rr = rr_start; rr <= rr_end; ++rr) {
                        int dr = rr - r;
                        if (dr < 0) {
                            dr = -dr;
                        }

                        long long row_sum = 0;
                        {
                            const int *p = &src[rr][left];
                            int remain = span;
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                            int idx = 0;
                            while (remain >= (int)vl) {
                                vint32m1_t vsrc = __riscv_vle32_v_i32m1(p + idx, vl);
                                vint64m2_t vsrc_w = __riscv_vwadd_vx_i64m2(vsrc, 0, vl);
                                vsum = __riscv_vadd_vv_i64m2(vsum, vsrc_w, vl);
                                idx += (int)vl;
                                remain -= (int)vl;
                            }
                            for (int i = 0; i < remain; ++i) {
                                row_sum += (long long)p[idx + i];
                            }

                            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vl);
                            long partial = 0;
                            __riscv_vse64_v_i64m1(&partial, vred, 1);
                            row_sum += (long long)partial;
                        }

                        int center_len = 0;
                        long long center_sum = 0;
                        int t = radius_half - dr;
                        if (t >= 0) {
                            int cl = c - t;
                            if (cl < left) {
                                cl = left;
                            }
                            int cr = c + t;
                            if (cr > right) {
                                cr = right;
                            }
                            if (cl <= cr) {
                                center_len = cr - cl + 1;
                                const int *p2 = &src[rr][cl];
                                int remain2 = center_len;

                                size_t vl2 = __riscv_vsetvl_e32m1((size_t)remain2);
                                vint64m2_t vsum2 = __riscv_vmv_v_x_i64m2(0, vl2);

                                int idx2 = 0;
                                while (remain2 >= (int)vl2) {
                                    vint32m1_t vsrc2 = __riscv_vle32_v_i32m1(p2 + idx2, vl2);
                                    vint64m2_t vsrc2_w = __riscv_vwadd_vx_i64m2(vsrc2, 0, vl2);
                                    vsum2 = __riscv_vadd_vv_i64m2(vsum2, vsrc2_w, vl2);
                                    idx2 += (int)vl2;
                                    remain2 -= (int)vl2;
                                }
                                for (int i = 0; i < remain2; ++i) {
                                    center_sum += (long long)p2[idx2 + i];
                                }

                                vint64m1_t vzero2 = __riscv_vmv_v_x_i64m1(0, 1);
                                vint64m1_t vred2 = __riscv_vredsum_vs_i64m2_i64m1(vsum2, vzero2, vl2);
                                long partial2 = 0;
                                __riscv_vse64_v_i64m1(&partial2, vred2, 1);
                                center_sum += (long long)partial2;
                            }
                        }

                        acc += row_sum + center_sum;
                        wsum += span + center_len;
                    }

                    dst[r][c] = (wsum > 0) ? (int)(acc / wsum) : src[r][c];
                }
            }
        }
    }
}
