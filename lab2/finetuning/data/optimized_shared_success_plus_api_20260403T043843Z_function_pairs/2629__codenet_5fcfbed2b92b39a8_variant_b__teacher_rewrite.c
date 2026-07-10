/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2629
 * Dataset record id: teacher::codenet_5fcfbed2b92b39a8_variant_b::grounded_direct_v1
 * sample_id: codenet_5fcfbed2b92b39a8_variant_b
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
int transform_matrix_by_index_pattern(const int *src, int rows, int cols, int src_stride,
                                      int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int index_id = r * cols + c;
            int x = index_id;
            int reversed = 0;

            while (x > 0) {
                reversed = reversed * 10 + (x % 10);
                x /= 10;
            }

            if (index_id == reversed) {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        const int *row_ptr = src + rr * src_stride;
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (cc >= 0 && cc < cols) {
                                sum += row_ptr[cc];
                            }
                            cc++;
                        }
                    }
                    rr++;
                }
                dst[r * dst_stride + c] = sum;
            } else {
                int block_r = (r / 2) * 2;
                int block_c = (c / 2) * 2;
                int block_sum = 0;
                int rr = block_r;

                while (rr < block_r + 2 && rr < rows) {
                    const int *row_ptr = src + rr * src_stride;
                    int cc = block_c;
                    while (cc < block_c + 2 && cc < cols) {
                        block_sum += row_ptr[cc];
                        cc++;
                    }
                    rr++;
                }

                dst[r * dst_stride + c] = block_sum;
            }

            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_matrix_by_index_pattern(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols) {
        return -1;
    }

    const ptrdiff_t pair_stride_bytes = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);

    for (int block_r = 0; block_r < rows; block_r += 2) {
        const int32_t *row0 = (const int32_t *)(src + (size_t)block_r * (size_t)src_stride);
        const int32_t *row1 = (block_r + 1 < rows) ? (const int32_t *)(src + (size_t)(block_r + 1) * (size_t)src_stride) : (const int32_t *)0;

        int32_t *dst0 = (int32_t *)(dst + (size_t)block_r * (size_t)dst_stride);
        int32_t *dst1 = (block_r + 1 < rows) ? (int32_t *)(dst + (size_t)(block_r + 1) * (size_t)dst_stride) : (int32_t *)0;

        const int pair_cols = cols / 2;
        int k = 0;
        while (k < pair_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_cols - k));

            const int32_t *r0_even = row0 + (size_t)2 * (size_t)k;
            const int32_t *r0_odd = r0_even + 1;
            vint32m1_t even0 = __riscv_vlse32_v_i32m1(r0_even, pair_stride_bytes, vl);
            vint32m1_t odd0 = __riscv_vlse32_v_i32m1(r0_odd, pair_stride_bytes, vl);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(even0, odd0, vl);

            if (row1) {
                const int32_t *r1_even = row1 + (size_t)2 * (size_t)k;
                const int32_t *r1_odd = r1_even + 1;
                vint32m1_t even1 = __riscv_vlse32_v_i32m1(r1_even, pair_stride_bytes, vl);
                vint32m1_t odd1 = __riscv_vlse32_v_i32m1(r1_odd, pair_stride_bytes, vl);
                vint32m1_t sum1 = __riscv_vadd_vv_i32m1(even1, odd1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, sum1, vl);
            }

            int32_t *d0_even = dst0 + (size_t)2 * (size_t)k;
            int32_t *d0_odd = d0_even + 1;
            __riscv_vsse32_v_i32m1(d0_even, pair_stride_bytes, sum, vl);
            __riscv_vsse32_v_i32m1(d0_odd, pair_stride_bytes, sum, vl);
            if (dst1) {
                int32_t *d1_even = dst1 + (size_t)2 * (size_t)k;
                int32_t *d1_odd = d1_even + 1;
                __riscv_vsse32_v_i32m1(d1_even, pair_stride_bytes, sum, vl);
                __riscv_vsse32_v_i32m1(d1_odd, pair_stride_bytes, sum, vl);
            }

            k += (int)vl;
        }

        if (cols & 1) {
            const int last_c = cols - 1;
            int32_t block_sum = row0[last_c];
            if (row1) {
                block_sum += row1[last_c];
            }
            dst0[last_c] = block_sum;
            if (dst1) {
                dst1[last_c] = block_sum;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int index_id = r * cols + c;
            int x = index_id;
            int reversed = 0;

            while (x > 0) {
                reversed = reversed * 10 + (x % 10);
                x /= 10;
            }

            if (index_id == reversed) {
                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr >= 0 && rr < rows) {
                        const int *row_ptr = src + rr * src_stride;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc >= 0 && cc < cols) {
                                sum += row_ptr[cc];
                            }
                        }
                    }
                }
                dst[r * dst_stride + c] = sum;
            }
        }
    }

    return 0;
}
