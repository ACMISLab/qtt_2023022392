/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2183
 * Dataset record id: teacher::codenet_4f616b525ae8f5e7_variant_b::grounded_direct_v1
 * sample_id: codenet_4f616b525ae8f5e7_variant_b
 * split: train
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
void blocked_neighborhood_average(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int block_size)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || block_size <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float sum = 0.0f;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;

                        const float *row_ptr = src + rr * src_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }

                    dst[r * dst_stride + c] = sum / (float)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_average(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int block_size)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || block_size <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int c = bc;

                int interior_start = bc < 1 ? 1 : bc;
                if (interior_start > c_end) interior_start = c_end;

                for (; c < interior_start; ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        const float *row_ptr = src + rr * src_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }
                    dst[r * dst_stride + c] = sum / (float)count;
                }

                int interior_end = c_end;
                if (interior_end > cols - 1) interior_end = cols - 1;
                if (interior_end < interior_start) interior_end = interior_start;

                if (r > 0 && r < rows - 1) {
                    const float *row_m1 = src + (r - 1) * src_stride;
                    const float *row_0 = src + r * src_stride;
                    const float *row_p1 = src + (r + 1) * src_stride;
                    float *dst_row = dst + r * dst_stride;

                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vfloat32m1_t sumv = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_m1 + c, vl), vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_m1 + c + 1, vl), vl);

                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_0 + c - 1, vl), vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_0 + c, vl), vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_0 + c + 1, vl), vl);

                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_p1 + c - 1, vl), vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_p1 + c, vl), vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row_p1 + c + 1, vl), vl);

                        sumv = __riscv_vfdiv_vf_f32m1(sumv, 9.0f, vl);
                        __riscv_vse32_v_f32m1(dst_row + c, sumv, vl);

                        c += (int)vl;
                    }
                }

                for (; c < c_end; ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        const float *row_ptr = src + rr * src_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }
                    dst[r * dst_stride + c] = sum / (float)count;
                }
            }
        }
    }
}
