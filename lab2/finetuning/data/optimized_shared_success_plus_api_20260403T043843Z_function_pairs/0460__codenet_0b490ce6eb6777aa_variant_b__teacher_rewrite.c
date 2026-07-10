/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0460
 * Dataset record id: teacher::codenet_0b490ce6eb6777aa_variant_b::grounded_direct_v1
 * sample_id: codenet_0b490ce6eb6777aa_variant_b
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
int block_neighborhood_diff(const int *src, int rows, int cols, int src_stride, int radius, int *dst, int dst_stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || radius < 0) {
        return -1;
    }

    long long total = 0;
    for (int bi = 0; bi < rows; bi += 4) {
        int i_end = bi + 4;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int r0 = i - radius;
                    int r1 = i + radius;
                    int c0 = j - radius;
                    int c1 = j + radius;

                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    long long sum = 0;
                    int count = 0;
                    for (int r = r0; r <= r1; ++r) {
                        const int *row_ptr = src + r * src_stride;
                        for (int c = c0; c <= c1; ++c) {
                            sum += row_ptr[c];
                            ++count;
                        }
                    }

                    int avg = (int)(sum / (long long)count);
                    int center = src[i * src_stride + j];
                    int diff = center - avg;
                    if (diff < 0) {
                        diff = -diff;
                    }

                    dst[i * dst_stride + j] = diff;
                    total += diff;
                }
            }
        }
    }

    return (int)(total & 0x7fffffff);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_diff(const int *src, int rows, int cols, int src_stride, int radius, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || radius < 0) {
        return -1;
    }

    long long total = 0;

    for (int bi = 0; bi < rows; bi += 4) {
        int i_end = bi + 4;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int r0 = i - radius;
                    int r1 = i + radius;
                    int c0 = j - radius;
                    int c1 = j + radius;

                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    long long sum = 0;
                    int count = 0;
                    int span = c1 - c0 + 1;

                    for (int r = r0; r <= r1; ++r) {
                        const int *row_ptr = src + r * src_stride;
                        const int *p = row_ptr + c0;
                        unsigned long rem = (unsigned long)span;

                        while (rem > 0) {
                            unsigned long vl = __riscv_vsetvl_e32m1(rem);
                            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                            vint64m1_t acc = __riscv_vmv_v_x_i64m1(0, 1);
                            vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(v, acc, vl);
                            long partial = 0;
                            __riscv_vse64_v_i64m1(&partial, red, 1);
                            sum += (long long)partial;

                            p += vl;
                            rem -= vl;
                        }

                        count += span;
                    }

                    {
                        int avg = (int)(sum / (long long)count);
                        int center = src[i * src_stride + j];
                        int diff = center - avg;
                        if (diff < 0) {
                            diff = -diff;
                        }

                        dst[i * dst_stride + j] = diff;
                        total += diff;
                    }
                }
            }
        }
    }

    return (int)(total & 0x7fffffff);
}
