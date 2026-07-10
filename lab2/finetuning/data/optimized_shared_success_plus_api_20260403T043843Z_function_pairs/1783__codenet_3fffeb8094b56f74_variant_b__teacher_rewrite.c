/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1783
 * Dataset record id: teacher::codenet_3fffeb8094b56f74_variant_b::grounded_direct_v1
 * sample_id: codenet_3fffeb8094b56f74_variant_b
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
int smooth_matrix_blocks(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int written = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + rr * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                            ++cnt;
                        }
                    }

                    dst[r * stride + c] = sum / (cnt > 0 ? cnt : 1);
                    ++written;
                }
            }
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_blocks(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int written = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;

                if (r > 0 && r < rows - 1) {
                    int interior_start = c < 1 ? 1 : c;
                    int interior_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    while (c < interior_start) {
                        int sum = 0;
                        int cnt = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            const int *row_ptr = src + rr * stride;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                sum += row_ptr[cc];
                                ++cnt;
                            }
                        }
                        dst[r * stride + c] = sum / (cnt > 0 ? cnt : 1);
                        ++written;
                        ++c;
                    }

                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        const int *row_m1 = src + (r - 1) * stride + c;
                        const int *row_0 = src + r * stride + c;
                        const int *row_p1 = src + (r + 1) * stride + c;

                        vint32m1_t m1_l = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
                        vint32m1_t m1_c = __riscv_vle32_v_i32m1(row_m1, vl);
                        vint32m1_t m1_r = __riscv_vle32_v_i32m1(row_m1 + 1, vl);

                        vint32m1_t z_l = __riscv_vle32_v_i32m1(row_0 - 1, vl);
                        vint32m1_t z_c = __riscv_vle32_v_i32m1(row_0, vl);
                        vint32m1_t z_r = __riscv_vle32_v_i32m1(row_0 + 1, vl);

                        vint32m1_t p1_l = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
                        vint32m1_t p1_c = __riscv_vle32_v_i32m1(row_p1, vl);
                        vint32m1_t p1_r = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

                        vint32m1_t s0 = __riscv_vadd_vv_i32m1(m1_l, m1_c, vl);
                        s0 = __riscv_vadd_vv_i32m1(s0, m1_r, vl);

                        vint32m1_t s1 = __riscv_vadd_vv_i32m1(z_l, z_c, vl);
                        s1 = __riscv_vadd_vv_i32m1(s1, z_r, vl);

                        vint32m1_t s2 = __riscv_vadd_vv_i32m1(p1_l, p1_c, vl);
                        s2 = __riscv_vadd_vv_i32m1(s2, p1_r, vl);

                        vint32m1_t sum_v = __riscv_vadd_vv_i32m1(s0, s1, vl);
                        sum_v = __riscv_vadd_vv_i32m1(sum_v, s2, vl);

                        vint32m1_t out_v = __riscv_vdiv_vx_i32m1(sum_v, 9, vl);
                        __riscv_vse32_v_i32m1(dst + r * stride + c, out_v, vl);

                        written += (int)vl;
                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    int sum = 0;
                    int cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + rr * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                            ++cnt;
                        }
                    }

                    dst[r * stride + c] = sum / (cnt > 0 ? cnt : 1);
                    ++written;
                    ++c;
                }
            }
        }
    }

    return written;
}
