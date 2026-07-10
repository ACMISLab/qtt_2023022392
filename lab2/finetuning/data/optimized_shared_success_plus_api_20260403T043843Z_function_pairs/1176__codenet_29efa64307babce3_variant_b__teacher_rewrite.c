/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1176
 * Dataset record id: teacher::codenet_29efa64307babce3_variant_b::grounded_direct_v1
 * sample_id: codenet_29efa64307babce3_variant_b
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
void tiled_neighbor_average(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w)
{
    int r, c, br, bc, rr, cc, dr, dc;

    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r * dst_stride + c] = 0;
        }
    }

    for (br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int cnt = 0;

                    for (dr = -1; dr <= 1; ++dr) {
                        rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (dc = -1; dc <= 1; ++dc) {
                            cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            sum += src[rr * src_stride + cc];
                            cnt += 1;
                        }
                    }

                    dst[r * dst_stride + c] = (sum + (cnt >> 1)) / cnt;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_average(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int vec_start = c_end;
                int vec_stop = c_end;

                if (r > 0 && r < rows - 1 && cols > 2) {
                    vec_start = bc > 1 ? bc : 1;
                    vec_stop = c_end < (cols - 1) ? c_end : (cols - 1);
                }

                int c = bc;
                for (; c < vec_start; ++c) {
                    int sum = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * src_stride + cc];
                            cnt += 1;
                        }
                    }
                    dst[r * dst_stride + c] = (sum + (cnt >> 1)) / cnt;
                }

                c = vec_start;
                while (c < vec_stop) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_stop - c));

                    const int32_t *row_m1 = (const int32_t *)(src + (r - 1) * src_stride + (c - 1));
                    const int32_t *row_0 = (const int32_t *)(src + r * src_stride + (c - 1));
                    const int32_t *row_p1 = (const int32_t *)(src + (r + 1) * src_stride + (c - 1));

                    vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1, vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + 2, vl);

                    vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + 2, vl);

                    vint32m1_t c0 = __riscv_vle32_v_i32m1(row_p1, vl);
                    vint32m1_t c1 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);
                    vint32m1_t c2 = __riscv_vle32_v_i32m1(row_p1 + 2, vl);

                    vint32m1_t sum_v = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    sum_v = __riscv_vadd_vv_i32m1(sum_v, a2, vl);
                    sum_v = __riscv_vadd_vv_i32m1(sum_v, b0, vl);
                    sum_v = __riscv_vadd_vv_i32m1(sum_v, b1, vl);
                    sum_v = __riscv_vadd_vv_i32m1(sum_v, b2, vl);
                    sum_v = __riscv_vadd_vv_i32m1(sum_v, c0, vl);
                    sum_v = __riscv_vadd_vv_i32m1(sum_v, c1, vl);
                    sum_v = __riscv_vadd_vv_i32m1(sum_v, c2, vl);
                    sum_v = __riscv_vadd_vx_i32m1(sum_v, 4, vl);

                    vint32m1_t out_v = __riscv_vdiv_vx_i32m1(sum_v, 9, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), out_v, vl);

                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int sum = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * src_stride + cc];
                            cnt += 1;
                        }
                    }
                    dst[r * dst_stride + c] = (sum + (cnt >> 1)) / cnt;
                }
            }
        }
    }
}
