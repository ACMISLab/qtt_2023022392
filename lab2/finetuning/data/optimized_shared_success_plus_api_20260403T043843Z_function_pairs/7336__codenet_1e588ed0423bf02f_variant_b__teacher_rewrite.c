/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7336
 * Dataset record id: teacher::codenet_1e588ed0423bf02f_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1e588ed0423bf02f_variant_b
 * split: test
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
int neighborhood_block_sum(const int *src, int *dst, int rows, int cols, int block_size) {
    int checksum = 0;
    if (rows <= 0 || cols <= 0 || block_size <= 0) {
        return 0;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                        }
                    }

                    dst[r * cols + c] = sum;
                    checksum += (sum & 1023);
                }
            }
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_block_sum(const int *src, int *dst, int rows, int cols, int block_size)
{
    int checksum = 0;
    if (rows <= 0 || cols <= 0 || block_size <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vchk_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                int interior_start = bc < 1 ? 1 : bc;
                int interior_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                while (c < interior_start) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const int *row_ptr = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                        }
                    }
                    dst[r * cols + c] = sum;
                    checksum += (sum & 1023);
                    ++c;
                }

                if (r > 0 && r < rows - 1) {
                    const int *row_m1_base = src + (r - 1) * cols;
                    const int *row_0_base = src + r * cols;
                    const int *row_p1_base = src + (r + 1) * cols;

                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                        const int *row_m1 = row_m1_base + c;
                        const int *row_0 = row_0_base + c;
                        const int *row_p1 = row_p1_base + c;

                        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 - 1), vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1), vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + 1), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v0, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);

                        v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 - 1), vl);
                        v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_0), vl);
                        v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + 1), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v0, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);

                        v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 - 1), vl);
                        v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1), vl);
                        v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + 1), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v0, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);

                        int *out_ptr = dst + r * cols + c;
                        __riscv_vse32_v_i32m1((int32_t *)out_ptr, vsum, vl);

                        vint32m1_t vchk = __riscv_vand_vx_i32m1(vsum, 1023, vl);
                        vchk_acc = __riscv_vadd_vv_i32m1(vchk_acc, vchk, vl);

                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const int *row_ptr = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                        }
                    }
                    dst[r * cols + c] = sum;
                    checksum += (sum & 1023);
                    ++c;
                }
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vchk_acc, vzero, vlmax);
    checksum += __riscv_vmv_x_s_i32m1_i32(vred);

    return checksum;
}
