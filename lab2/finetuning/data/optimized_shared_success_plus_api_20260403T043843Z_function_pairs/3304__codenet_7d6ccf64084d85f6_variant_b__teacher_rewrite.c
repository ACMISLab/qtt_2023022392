/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3304
 * Dataset record id: teacher::codenet_7d6ccf64084d85f6_variant_b::grounded_direct_v1
 * sample_id: codenet_7d6ccf64084d85f6_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void block_neighborhood_blur(const float *src, float *dst, int rows, int cols, int block_rows, int block_cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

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
                for (int c = bc; c < c_end; ++c) {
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
                            count += 1;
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
void block_neighborhood_blur(const float *src, float *dst, int rows, int cols, int block_rows, int block_cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    const float inv9 = 1.0f / 9.0f;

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
                if (r > 0 && r < rows - 1) {
                    int c_vec_start = bc;
                    if (c_vec_start < 1) {
                        c_vec_start = 1;
                    }
                    if (c_vec_start > c_end) {
                        c_vec_start = c_end;
                    }

                    int c_vec_end = c_end;
                    if (c_vec_end > cols - 1) {
                        c_vec_end = cols - 1;
                    }
                    if (c_vec_end < c_vec_start) {
                        c_vec_end = c_vec_start;
                    }

                    for (int c = bc; c < c_vec_start; ++c) {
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
                                count += 1;
                            }
                        }
                        dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                    }

                    const float *row_m1 = src + (r - 1) * cols;
                    const float *row_0 = src + r * cols;
                    const float *row_p1 = src + (r + 1) * cols;
                    float *dst_row = dst + r * cols;

                    int c = c_vec_start;
                    while (c < c_vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_vec_end - c));

                        vfloat32m1_t sum = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_m1 + c, vl), vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_m1 + c + 1, vl), vl);

                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_0 + c - 1, vl), vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_0 + c, vl), vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_0 + c + 1, vl), vl);

                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_p1 + c - 1, vl), vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_p1 + c, vl), vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row_p1 + c + 1, vl), vl);

                        sum = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                        __riscv_vse32_v_f32m1(dst_row + c, sum, vl);

                        c += (int)vl;
                    }

                    for (int c = c_vec_end; c < c_end; ++c) {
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
                                count += 1;
                            }
                        }
                        dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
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
                                count += 1;
                            }
                        }
                        dst[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                    }
                }
            }
        }
    }
}
