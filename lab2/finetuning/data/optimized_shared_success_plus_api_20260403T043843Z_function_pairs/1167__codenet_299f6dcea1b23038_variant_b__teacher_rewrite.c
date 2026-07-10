/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1167
 * Dataset record id: teacher::codenet_299f6dcea1b23038_variant_b::grounded_direct_v1
 * sample_id: codenet_299f6dcea1b23038_variant_b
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
int count_block_neighborhood_matches(int rows, int cols, const int mat[rows][cols], int block, int target) {
    if (rows <= 0 || cols <= 0 || block <= 0) {
        return 0;
    }

    int hits = 0;
    for (int br = 0; br + block <= rows; br += block) {
        for (int bc = 0; bc + block <= cols; bc += block) {
            int sum = 0;
            for (int r = br; r < br + block; ++r) {
                for (int c = bc; c < bc + block; ++c) {
                    int neighbor_sum = 0;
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
                            neighbor_sum += mat[rr][cc];
                        }
                    }
                    sum += neighbor_sum;
                }
            }
            if (sum == target) {
                ++hits;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_neighborhood_matches(int rows, int cols, const int mat[rows][cols], int block, int target)
{
    if (rows <= 0 || cols <= 0 || block <= 0) {
        return 0;
    }

    int hits = 0;

    for (int br = 0; br + block <= rows; br += block) {
        for (int bc = 0; bc + block <= cols; bc += block) {
            int sum = 0;
            int block_row_end = br + block;
            int block_col_end = bc + block;

            for (int r = br; r < block_row_end; ++r) {
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    const int32_t *row_ptr = (const int32_t *)mat[rr];

                    for (int dc = -1; dc <= 1; ++dc) {
                        int c_start = bc;
                        int c_end = block_col_end;

                        if (dc == -1) {
                            if (c_start < 1) {
                                c_start = 1;
                            }
                        } else if (dc == 1) {
                            if (c_end > cols - 1) {
                                c_end = cols - 1;
                            }
                        }

                        if (c_start >= c_end) {
                            continue;
                        }

                        int cc_start = c_start + dc;
                        int len = c_end - c_start;
                        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
                        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                        int offset = 0;
                        while (offset < len) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - offset));
                            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + cc_start + offset, vl);
                            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                            offset += (int)vl;
                        }

                        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
                        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vlmax);

                        int32_t partial = 0;
                        __riscv_vse32_v_i32m1(&partial, red, 1);
                        sum += (int)partial;
                    }
                }
            }

            if (sum == target) {
                ++hits;
            }
        }
    }

    return hits;
}
