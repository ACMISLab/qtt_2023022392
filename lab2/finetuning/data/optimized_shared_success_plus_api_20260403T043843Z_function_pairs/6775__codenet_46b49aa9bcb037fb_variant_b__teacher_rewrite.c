/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6775
 * Dataset record id: teacher::codenet_46b49aa9bcb037fb_variant_b::grounded_direct_v1
 * sample_id: codenet_46b49aa9bcb037fb_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void blockwise_neighbor_sum_2d(const float *src, float *dst, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0)
        return;

    int br = 0;
    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows)
            r_end = rows;

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols)
                c_end = cols;

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    float sum = 0.0f;

                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            const float *row_ptr = src + rr * stride;
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols)
                                    sum += row_ptr[cc];
                                cc++;
                            }
                        }
                        rr++;
                    }

                    dst[r * stride + c] = sum;
                    c++;
                }
                r++;
            }

            bc += block_cols;
        }

        br += block_rows;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_neighbor_sum_2d(const float *src, float *dst, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0)
        return;

    int br = 0;
    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows)
            r_end = rows;

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols)
                c_end = cols;

            int r = br;
            while (r < r_end) {
                float *dst_row = dst + r * stride;
                int c = bc;

                int vec_start = bc < 1 ? 1 : bc;
                int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                while (c < vec_start) {
                    float sum = 0.0f;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            const float *row_ptr = src + rr * stride;
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols)
                                    sum += row_ptr[cc];
                                cc++;
                            }
                        }
                        rr++;
                    }
                    dst_row[c] = sum;
                    c++;
                }

                if (r > 0 && r < (rows - 1) && vec_start < vec_end) {
                    const float *row_m1 = src + (r - 1) * stride;
                    const float *row_0 = src + r * stride;
                    const float *row_p1 = src + (r + 1) * stride;

                    int vc = vec_start;
                    while (vc < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - vc));

                        vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_m1 + vc - 1, vl);
                        vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_m1 + vc, vl);
                        vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_m1 + vc + 1, vl);

                        vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_0 + vc - 1, vl);
                        vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_0 + vc, vl);
                        vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_0 + vc + 1, vl);

                        vfloat32m1_t c0 = __riscv_vle32_v_f32m1(row_p1 + vc - 1, vl);
                        vfloat32m1_t c1 = __riscv_vle32_v_f32m1(row_p1 + vc, vl);
                        vfloat32m1_t c2 = __riscv_vle32_v_f32m1(row_p1 + vc + 1, vl);

                        vfloat32m1_t sum_m1 = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                        sum_m1 = __riscv_vfadd_vv_f32m1(sum_m1, a2, vl);
                        vfloat32m1_t sum_0 = __riscv_vfadd_vv_f32m1(b0, b1, vl);
                        sum_0 = __riscv_vfadd_vv_f32m1(sum_0, b2, vl);
                        vfloat32m1_t sum_p1 = __riscv_vfadd_vv_f32m1(c0, c1, vl);
                        sum_p1 = __riscv_vfadd_vv_f32m1(sum_p1, c2, vl);

                        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(sum_m1, sum_0, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, sum_p1, vl);

                        __riscv_vse32_v_f32m1(dst_row + vc, sum, vl);
                        vc += (int)vl;
                    }
                    c = vec_end;
                }

                while (c < c_end) {
                    float sum = 0.0f;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            const float *row_ptr = src + rr * stride;
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols)
                                    sum += row_ptr[cc];
                                cc++;
                            }
                        }
                        rr++;
                    }
                    dst_row[c] = sum;
                    c++;
                }

                r++;
            }

            bc += block_cols;
        }

        br += block_rows;
    }
}
