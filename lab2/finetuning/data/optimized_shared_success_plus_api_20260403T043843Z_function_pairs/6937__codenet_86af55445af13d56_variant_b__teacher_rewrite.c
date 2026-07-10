/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6937
 * Dataset record id: teacher::codenet_86af55445af13d56_variant_b::grounded_direct_v1
 * sample_id: codenet_86af55445af13d56_variant_b
 * split: val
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
void blocked_neighborhood_sum(const float *src, float *dst, int rows, int cols, int stride, int block_rows, int block_cols) {
    if (rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0) {
        return;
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
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    float acc = 0.0f;

                    for (int rr = r0; rr <= r1; ++rr) {
                        const float *row_ptr = src + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            acc += row_ptr[cc];
                        }
                    }

                    dst[r * stride + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_sum(const float *src, float *dst, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0) {
        return;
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
                int c = bc;
                int vec_start = bc < 1 ? 1 : bc;
                int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                for (; c < vec_start; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    float acc = 0.0f;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const float *row_ptr = src + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            acc += row_ptr[cc];
                        }
                    }
                    dst[r * stride + c] = acc;
                }

                if (r > 0 && r + 1 < rows && vec_start < vec_end) {
                    const float *row_m1 = src + (r - 1) * stride;
                    const float *row_0 = src + r * stride;
                    const float *row_p1 = src + (r + 1) * stride;
                    float *dst_row = dst + r * stride;

                    int cv = vec_start;
                    while (cv < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - cv));

                        vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_m1 + (cv - 1), vl);
                        vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_m1 + cv, vl);
                        vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_m1 + (cv + 1), vl);
                        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);

                        vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_0 + (cv - 1), vl);
                        vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_0 + cv, vl);
                        vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_0 + (cv + 1), vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);

                        vfloat32m1_t c0v = __riscv_vle32_v_f32m1(row_p1 + (cv - 1), vl);
                        vfloat32m1_t c1v = __riscv_vle32_v_f32m1(row_p1 + cv, vl);
                        vfloat32m1_t c2v = __riscv_vle32_v_f32m1(row_p1 + (cv + 1), vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, c0v, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, c1v, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, c2v, vl);

                        __riscv_vse32_v_f32m1(dst_row + cv, sum, vl);
                        cv += (int)vl;
                    }
                    c = vec_end;
                } else {
                    for (; c < vec_end; ++c) {
                        int r0 = (r > 0) ? (r - 1) : r;
                        int r1 = (r + 1 < rows) ? (r + 1) : r;
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;
                        float acc = 0.0f;
                        for (int rr = r0; rr <= r1; ++rr) {
                            const float *row_ptr = src + rr * stride;
                            for (int cc = c0; cc <= c1; ++cc) {
                                acc += row_ptr[cc];
                            }
                        }
                        dst[r * stride + c] = acc;
                    }
                }

                for (; c < c_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    float acc = 0.0f;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const float *row_ptr = src + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            acc += row_ptr[cc];
                        }
                    }
                    dst[r * stride + c] = acc;
                }
            }
        }
    }
}
