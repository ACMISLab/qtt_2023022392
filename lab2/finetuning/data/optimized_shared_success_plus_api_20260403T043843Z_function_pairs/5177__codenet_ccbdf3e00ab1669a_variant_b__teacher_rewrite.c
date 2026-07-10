/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5177
 * Dataset record id: teacher::codenet_ccbdf3e00ab1669a_variant_b::grounded_direct_v1
 * sample_id: codenet_ccbdf3e00ab1669a_variant_b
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
void tilewise_neighbor_smooth_and_rank(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    if (src_stride < cols || dst_stride < cols || tile_h <= 0 || tile_w <= 0) return;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    sum += src[rr * src_stride + cc];
                    ++cnt;
                }
            }
            dst[r * dst_stride + c] = sum / cnt;
        }
    }

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) r_end = rows;

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) c_end = cols;

            int width = c_end - tc;
            for (int r = tr; r < r_end; ++r) {
                for (int phase = 0; phase < width; ++phase) {
                    int c = tc + (phase & 1);
                    for (; c + 1 < c_end; c += 2) {
                        int left = r * dst_stride + c;
                        int right = left + 1;
                        if (dst[right] > dst[left]) {
                            int tmp = dst[left];
                            dst[left] = dst[right];
                            dst[right] = tmp;
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tilewise_neighbor_smooth_and_rank(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    if (src_stride < cols || dst_stride < cols || tile_h <= 0 || tile_w <= 0) return;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int cnt = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) continue;
                        sum += src[rr * src_stride + cc];
                        ++cnt;
                    }
                }
                dst[r * dst_stride + c] = sum / cnt;
            }
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = dr;
                if (rr < 0 || rr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    sum += src[rr * src_stride + cc];
                    ++cnt;
                }
            }
            dst[c] = sum / cnt;
        }

        for (int r = 1; r < rows - 1; ++r) {
            int sum0 = 0;
            int cnt0 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = 0; dc <= 1; ++dc) {
                    int cc = dc;
                    if (cc >= cols) continue;
                    sum0 += src[rr * src_stride + cc];
                    ++cnt0;
                }
            }
            dst[r * dst_stride] = sum0 / cnt0;

            int c = 1;
            int interior_end = cols - 1;
            int *out_row = dst + r * dst_stride;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                const int *row_prev = src + (r - 1) * src_stride + c;
                const int *row_curr = src + r * src_stride + c;
                const int *row_next = src + (r + 1) * src_stride + c;

                vint32m1_t v00 = __riscv_vle32_v_i32m1(row_prev - 1, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(row_prev, vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1(row_prev + 1, vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1(row_curr - 1, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(row_curr, vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1(row_curr + 1, vl);
                vint32m1_t v20 = __riscv_vle32_v_i32m1(row_next - 1, vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1(row_next, vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1(row_next + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, 9, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vavg, vl);

                c += (int)vl;
            }

            int sum1 = 0;
            int cnt1 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 0; ++dc) {
                    int cc = (cols - 1) + dc;
                    if (cc < 0 || cc >= cols) continue;
                    sum1 += src[rr * src_stride + cc];
                    ++cnt1;
                }
            }
            dst[r * dst_stride + (cols - 1)] = sum1 / cnt1;
        }

        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    sum += src[rr * src_stride + cc];
                    ++cnt;
                }
            }
            dst[r * dst_stride + c] = sum / cnt;
        }
    }

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) r_end = rows;

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) c_end = cols;

            int width = c_end - tc;
            for (int r = tr; r < r_end; ++r) {
                for (int phase = 0; phase < width; ++phase) {
                    int c = tc + (phase & 1);
                    for (; c + 1 < c_end; c += 2) {
                        int left = r * dst_stride + c;
                        int right = left + 1;
                        if (dst[right] > dst[left]) {
                            int tmp = dst[left];
                            dst[left] = dst[right];
                            dst[right] = tmp;
                        }
                    }
                }
            }
        }
    }
}
