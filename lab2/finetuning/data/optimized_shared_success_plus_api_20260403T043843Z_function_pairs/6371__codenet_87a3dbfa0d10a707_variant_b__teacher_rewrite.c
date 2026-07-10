/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6371
 * Dataset record id: teacher::codenet_87a3dbfa0d10a707_variant_b::skeleton_first_v1
 * sample_id: codenet_87a3dbfa0d10a707_variant_b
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
int blocked_neighborhood_prefix(const int *src, int *dst, int rows, int cols, int stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            dst[base + c] = 0;
        }
    }

    const int block_h = 4;
    const int block_w = 8;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        int row_off = rr * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += src[row_off + cc];
                        }
                    }
                    dst[r * stride + c] = sum;
                }
            }
        }
    }

    int checksum = 0;
    for (int r = 0; r < rows; ++r) {
        int run = 0;
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            run += dst[base + c];
            dst[base + c] = run;
            checksum ^= (run + r + c);
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighborhood_prefix(const int *src, int *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        int c = 0;
        for (; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + base + c, vz, vl);
            c += (int)vl;
        }
    }

    const int block_h = 4;
    const int block_w = 8;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int row_base = r * stride;

                int inner_start = bc < 1 ? 1 : bc;
                int inner_end = c_end > (cols - 1) ? (cols - 1) : c_end;
                if (r <= 0 || r >= rows - 1) {
                    inner_start = inner_end;
                }

                for (int c = bc; c < inner_start; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        int row_off = rr * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += src[row_off + cc];
                        }
                    }
                    dst[row_base + c] = sum;
                }

                int c = inner_start;
                const int *row_m1 = src + (r - 1) * stride;
                const int *row_0 = src + r * stride;
                const int *row_p1 = src + (r + 1) * stride;
                while (c < inner_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));

                    vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

                    vint32m1_t v0 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v2, vl);

                    v0 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                    v1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
                    v2 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v2, vl);

                    v0 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                    v1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                    v2 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v2, vl);

                    __riscv_vse32_v_i32m1(dst + row_base + c, sum, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        int row_off = rr * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += src[row_off + cc];
                        }
                    }
                    dst[row_base + c] = sum;
                }
            }
        }
    }

    int checksum = 0;
    for (int r = 0; r < rows; ++r) {
        int run = 0;
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            run += dst[base + c];
            dst[base + c] = run;
            checksum ^= (run + r + c);
        }
    }

    return checksum;
}
