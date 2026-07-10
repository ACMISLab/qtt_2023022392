/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5186
 * Dataset record id: teacher::codenet_cd5794bd2da7098a_variant_b::grounded_direct_v1
 * sample_id: codenet_cd5794bd2da7098a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long compute_blocked_local_variation(const int *matrix, int *variation, int rows, int cols, int block_rows, int block_cols) {
    if (matrix == 0 || variation == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (block_rows <= 0) {
        block_rows = rows;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    long long total_variation = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;

                for (int c = bc; c < c_end; ++c) {
                    int center = matrix[row_base + c];
                    int local_variation = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        int nrow_base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                                continue;
                            }

                            int diff = matrix[nrow_base + nc] - center;
                            local_variation += (diff >= 0) ? diff : -diff;
                        }
                    }

                    variation[row_base + c] = local_variation;
                    total_variation += local_variation;
                }
            }
        }
    }

    return total_variation;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compute_blocked_local_variation(const int *matrix, int *variation, int rows, int cols, int block_rows, int block_cols)
{
    if (matrix == 0 || variation == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (block_rows <= 0) {
        block_rows = rows;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    long long total_variation = 0;

    if (matrix == variation) {
        for (int br = 0; br < rows; br += block_rows) {
            int r_end = br + block_rows;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += block_cols) {
                int c_end = bc + block_cols;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int r = br; r < r_end; ++r) {
                    int row_base = r * cols;

                    for (int c = bc; c < c_end; ++c) {
                        int center = matrix[row_base + c];
                        int local_variation = 0;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = r + dr;
                            if (nr < 0 || nr >= rows) {
                                continue;
                            }

                            int nrow_base = nr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = c + dc;
                                if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                                    continue;
                                }

                                int diff = matrix[nrow_base + nc] - center;
                                local_variation += (diff >= 0) ? diff : -diff;
                            }
                        }

                        variation[row_base + c] = local_variation;
                        total_variation += local_variation;
                    }
                }
            }
        }

        return total_variation;
    }

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t v_total = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                int c = bc;

                if (r > 0 && r + 1 < rows) {
                    int vec_start = (bc < 1) ? 1 : bc;
                    int vec_end = (c_end > (cols - 1)) ? (cols - 1) : c_end;

                    const int *row_ptr = matrix + row_base;
                    const int *row_above_ptr = matrix + (r - 1) * cols;
                    const int *row_below_ptr = matrix + (r + 1) * cols;
                    int *out_ptr = variation + row_base;

                    for (; c < vec_start; ++c) {
                        int center = row_ptr[c];
                        int local_variation = 0;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = r + dr;
                            if (nr < 0 || nr >= rows) {
                                continue;
                            }

                            int nrow_base = nr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = c + dc;
                                if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                                    continue;
                                }

                                int diff = matrix[nrow_base + nc] - center;
                                local_variation += (diff >= 0) ? diff : -diff;
                            }
                        }

                        out_ptr[c] = local_variation;
                        total_variation += local_variation;
                    }

                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                        vuint32m1_t u_sum = __riscv_vmv_v_x_u32m1(0, vl);

                        vint32m1_t v_n00 = __riscv_vle32_v_i32m1((const int32_t *)(row_above_ptr + c - 1), vl);
                        vint32m1_t v_n01 = __riscv_vle32_v_i32m1((const int32_t *)(row_above_ptr + c), vl);
                        vint32m1_t v_n02 = __riscv_vle32_v_i32m1((const int32_t *)(row_above_ptr + c + 1), vl);
                        vint32m1_t v_n10 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c - 1), vl);
                        vint32m1_t v_n12 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c + 1), vl);
                        vint32m1_t v_n20 = __riscv_vle32_v_i32m1((const int32_t *)(row_below_ptr + c - 1), vl);
                        vint32m1_t v_n21 = __riscv_vle32_v_i32m1((const int32_t *)(row_below_ptr + c), vl);
                        vint32m1_t v_n22 = __riscv_vle32_v_i32m1((const int32_t *)(row_below_ptr + c + 1), vl);

                        vuint32m1_t u_abs;
                        vuint32m1_t u_diff;
                        vuint32m1_t u_sign;
                        vint32m1_t v_diff;
                        vint32m1_t v_sign;

                        v_diff = __riscv_vsub_vv_i32m1(v_n00, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        v_diff = __riscv_vsub_vv_i32m1(v_n01, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        v_diff = __riscv_vsub_vv_i32m1(v_n02, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        v_diff = __riscv_vsub_vv_i32m1(v_n10, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        v_diff = __riscv_vsub_vv_i32m1(v_n12, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        v_diff = __riscv_vsub_vv_i32m1(v_n20, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        v_diff = __riscv_vsub_vv_i32m1(v_n21, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        v_diff = __riscv_vsub_vv_i32m1(v_n22, v_center, vl);
                        v_sign = __riscv_vsra_vx_i32m1(v_diff, 31, vl);
                        u_diff = __riscv_vreinterpret_v_i32m1_u32m1(v_diff);
                        u_sign = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                        u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u_diff, u_sign, vl), u_sign, vl);
                        u_sum = __riscv_vadd_vv_u32m1(u_sum, u_abs, vl);

                        vint32m1_t v_sum = __riscv_vreinterpret_v_u32m1_i32m1(u_sum);
                        __riscv_vse32_v_i32m1((int32_t *)(out_ptr + c), v_sum, vl);
                        v_total = __riscv_vwadd_wv_i64m2(v_total, v_sum, vl);

                        c += (int)vl;
                    }
                }

                for (; c < c_end; ++c) {
                    int center = matrix[row_base + c];
                    int local_variation = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        int nrow_base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                                continue;
                            }

                            int diff = matrix[nrow_base + nc] - center;
                            local_variation += (diff >= 0) ? diff : -diff;
                        }
                    }

                    variation[row_base + c] = local_variation;
                    total_variation += local_variation;
                }
            }
        }
    }

    vlmax = __riscv_vsetvlmax_e64m2();
    vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_red = __riscv_vredsum_vs_i64m2_i64m1(v_total, v_zero, vlmax);
    int64_t red_buf[1];
    __riscv_vse64_v_i64m1(red_buf, v_red, 1);
    total_variation += (long long)red_buf[0];

    return total_variation;
}
