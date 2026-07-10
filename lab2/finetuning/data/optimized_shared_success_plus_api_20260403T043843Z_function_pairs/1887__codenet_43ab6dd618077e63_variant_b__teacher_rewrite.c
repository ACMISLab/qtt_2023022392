/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1887
 * Dataset record id: teacher::codenet_43ab6dd618077e63_variant_b::grounded_direct_v1
 * sample_id: codenet_43ab6dd618077e63_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_fp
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
void blocked_neighborhood_filter(const float *src, float *dst, int rows, int cols, int block_h, int block_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int block_rows = (rows + block_h - 1) / block_h;
    int block_cols = (cols + block_w - 1) / block_w;

    int row_order[block_rows];
    int row_tail[block_rows];
    int col_order[block_cols];
    int col_tail[block_cols];

    int row_len = 0;
    int row_tail_len = 0;
    for (int br = 0; br < block_rows; ++br) {
        if ((br & 1) == 0) {
            row_order[row_len++] = br;
        } else {
            row_tail[row_tail_len++] = br;
        }
    }
    while (row_tail_len > 0) {
        row_order[row_len++] = row_tail[--row_tail_len];
    }

    int col_len = 0;
    int col_tail_len = 0;
    for (int bc = 0; bc < block_cols; ++bc) {
        if ((bc % 3) != 2) {
            col_order[col_len++] = bc;
        } else {
            col_tail[col_tail_len++] = bc;
        }
    }
    while (col_tail_len > 0) {
        col_order[col_len++] = col_tail[--col_tail_len];
    }

    for (int bri = 0; bri < row_len; ++bri) {
        int r0 = row_order[bri] * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bci = 0; bci < col_len; ++bci) {
            int c0 = col_order[bci] * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    float sum = 0.0f;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const float *row_ptr = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }

                    dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_filter(const float *src, float *dst, int rows, int cols, int block_h, int block_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    const float inv9 = 1.0f / 9.0f;

    int block_rows = (rows + block_h - 1) / block_h;
    int block_cols = (cols + block_w - 1) / block_w;

    int row_order[block_rows];
    int row_tail[block_rows];
    int col_order[block_cols];
    int col_tail[block_cols];

    int row_len = 0;
    int row_tail_len = 0;
    for (int br = 0; br < block_rows; ++br) {
        if ((br & 1) == 0) {
            row_order[row_len++] = br;
        } else {
            row_tail[row_tail_len++] = br;
        }
    }
    while (row_tail_len > 0) {
        row_order[row_len++] = row_tail[--row_tail_len];
    }

    int col_len = 0;
    int col_tail_len = 0;
    for (int bc = 0; bc < block_cols; ++bc) {
        if ((bc % 3) != 2) {
            col_order[col_len++] = bc;
        } else {
            col_tail[col_tail_len++] = bc;
        }
    }
    while (col_tail_len > 0) {
        col_order[col_len++] = col_tail[--col_tail_len];
    }

    for (int bri = 0; bri < row_len; ++bri) {
        int r0 = row_order[bri] * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bci = 0; bci < col_len; ++bci) {
            int c0 = col_order[bci] * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            for (int r = r0; r < r1; ++r) {
                int left_end = c1 < 1 ? c1 : 1;
                for (int c = c0; c < left_end; ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const float *row_ptr = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }
                    dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                }

                int mid_start = c0 > 1 ? c0 : 1;
                int mid_end = c1 < (cols - 1) ? c1 : (cols - 1);

                if (mid_start < mid_end) {
                    if (r > 0 && r < (rows - 1)) {
                        const float *row_m1 = src + (r - 1) * cols;
                        const float *row_0 = src + r * cols;
                        const float *row_p1 = src + (r + 1) * cols;
                        float *out_row = dst + r * cols;
                        int c = mid_start;
                        while (c < mid_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));

                            vfloat32m1_t m_l = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
                            vfloat32m1_t m_c = __riscv_vle32_v_f32m1(row_m1 + c, vl);
                            vfloat32m1_t m_r = __riscv_vle32_v_f32m1(row_m1 + c + 1, vl);

                            vfloat32m1_t z_l = __riscv_vle32_v_f32m1(row_0 + c - 1, vl);
                            vfloat32m1_t z_c = __riscv_vle32_v_f32m1(row_0 + c, vl);
                            vfloat32m1_t z_r = __riscv_vle32_v_f32m1(row_0 + c + 1, vl);

                            vfloat32m1_t p_l = __riscv_vle32_v_f32m1(row_p1 + c - 1, vl);
                            vfloat32m1_t p_c = __riscv_vle32_v_f32m1(row_p1 + c, vl);
                            vfloat32m1_t p_r = __riscv_vle32_v_f32m1(row_p1 + c + 1, vl);

                            vfloat32m1_t s0 = __riscv_vfadd_vv_f32m1(m_l, m_c, vl);
                            s0 = __riscv_vfadd_vv_f32m1(s0, m_r, vl);
                            s0 = __riscv_vfadd_vv_f32m1(s0, z_l, vl);
                            s0 = __riscv_vfadd_vv_f32m1(s0, z_c, vl);
                            s0 = __riscv_vfadd_vv_f32m1(s0, z_r, vl);
                            s0 = __riscv_vfadd_vv_f32m1(s0, p_l, vl);
                            s0 = __riscv_vfadd_vv_f32m1(s0, p_c, vl);
                            s0 = __riscv_vfadd_vv_f32m1(s0, p_r, vl);

                            s0 = __riscv_vfmul_vf_f32m1(s0, inv9, vl);
                            __riscv_vse32_v_f32m1(out_row + c, s0, vl);
                            c += (int)vl;
                        }
                    } else {
                        for (int c = mid_start; c < mid_end; ++c) {
                            float sum = 0.0f;
                            int count = 0;
                            for (int dr = -1; dr <= 1; ++dr) {
                                int rr = r + dr;
                                if (rr < 0 || rr >= rows) {
                                    continue;
                                }
                                const float *row_ptr = src + rr * cols;
                                for (int dc = -1; dc <= 1; ++dc) {
                                    int cc = c + dc;
                                    if (cc < 0 || cc >= cols) {
                                        continue;
                                    }
                                    sum += row_ptr[cc];
                                    ++count;
                                }
                            }
                            dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                        }
                    }
                }

                int right_start = c0 > (cols - 1) ? c0 : (cols - 1);
                if (right_start < left_end) {
                    right_start = left_end;
                }
                if (right_start < mid_end) {
                    right_start = mid_end;
                }
                for (int c = right_start; c < c1; ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const float *row_ptr = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }
                    dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                }
            }
        }
    }
}
