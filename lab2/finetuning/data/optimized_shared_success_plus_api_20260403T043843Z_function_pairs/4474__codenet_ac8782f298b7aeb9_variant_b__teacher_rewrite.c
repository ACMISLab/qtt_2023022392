/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4474
 * Dataset record id: teacher::codenet_ac8782f298b7aeb9_variant_b::grounded_direct_v1
 * sample_id: codenet_ac8782f298b7aeb9_variant_b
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
int block_neighborhood_accumulate(const int *src, int rows, int cols, int block_h, int block_w, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    const int dr[10] = {-1, -1, -1, 0, 0, 0, 1, 1, 1, 2};
    const int dc[10] = {-1, 0, 1, -1, 0, 1, -1, 0, 1, 0};
    int checksum = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int k = 0; k < 10; ++k) {
                        int rr = r + dr[k];
                        int cc = c + dc[k];
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * cols + cc];
                        }
                    }
                    dst[r * cols + c] = sum;
                    checksum += (sum & 255);
                }
            }
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_accumulate(const int *src, int rows, int cols, int block_h, int block_w, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    const int dr[10] = {-1, -1, -1, 0, 0, 0, 1, 1, 1, 2};
    const int dc[10] = {-1, 0, 1, -1, 0, 1, -1, 0, 1, 0};
    int checksum = 0;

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
                int *dst_row = dst + r * cols;

                if (r >= 1 && r <= rows - 3 && cols >= 3) {
                    int vec_l = (bc < 1) ? 1 : bc;
                    int vec_r = (c_end > (cols - 1)) ? (cols - 1) : c_end;

                    for (int c = bc; c < vec_l; ++c) {
                        int sum = 0;
                        for (int k = 0; k < 10; ++k) {
                            int rr = r + dr[k];
                            int cc = c + dc[k];
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                sum += src[rr * cols + cc];
                            }
                        }
                        dst_row[c] = sum;
                        checksum += (sum & 255);
                    }

                    if (vec_l < vec_r) {
                        const int32_t *row_m1 = (const int32_t *)(src + (r - 1) * cols);
                        const int32_t *row_0 = (const int32_t *)(src + r * cols);
                        const int32_t *row_p1 = (const int32_t *)(src + (r + 1) * cols);
                        const int32_t *row_p2 = (const int32_t *)(src + (r + 2) * cols);

                        for (int c = vec_l; c < vec_r;) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_r - c));
                            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t v;

                            v = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                            v = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                            v = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);

                            v = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                            v = __riscv_vle32_v_i32m1(row_0 + c, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                            v = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);

                            v = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                            v = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                            v = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);

                            v = __riscv_vle32_v_i32m1(row_p2 + c, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);

                            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), acc, vl);

                            vint32m1_t bytes = __riscv_vand_vx_i32m1(acc, 255, vl);
                            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(bytes, vzero, vl);
                            checksum += __riscv_vmv_x_s_i32m1_i32(red);

                            c += (int)vl;
                        }
                    }

                    for (int c = vec_r; c < c_end; ++c) {
                        int sum = 0;
                        for (int k = 0; k < 10; ++k) {
                            int rr = r + dr[k];
                            int cc = c + dc[k];
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                sum += src[rr * cols + cc];
                            }
                        }
                        dst_row[c] = sum;
                        checksum += (sum & 255);
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        int sum = 0;
                        for (int k = 0; k < 10; ++k) {
                            int rr = r + dr[k];
                            int cc = c + dc[k];
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                sum += src[rr * cols + cc];
                            }
                        }
                        dst_row[c] = sum;
                        checksum += (sum & 255);
                    }
                }
            }
        }
    }

    return checksum;
}
