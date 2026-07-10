/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4454
 * Dataset record id: teacher::codenet_abf34b3fd0e43cf6_variant_b::grounded_direct_v1
 * sample_id: codenet_abf34b3fd0e43cf6_variant_b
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
void block_neighborhood_filter_and_sort_rows(const int *src, int *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    const int tile = 4;
    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long sum = 0;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += src[rr * cols + cc];
                            ++count;
                        }
                    }

                    dst[r * cols + c] = (int)(sum / count);
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row = dst + r * cols;
        for (int i = 1; i < cols; ++i) {
            int key = row[i];
            int j = i - 1;
            while (j >= 0 && row[j] > key) {
                row[j + 1] = row[j];
                --j;
            }
            row[j + 1] = key;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_filter_and_sort_rows(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    const int tile = 4;
    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;

                if (r > 0 && r < rows - 1) {
                    int vec_begin = bc < 1 ? 1 : bc;
                    int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (int c = bc; c < vec_begin; ++c) {
                        long sum = 0;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += src[rr * cols + cc];
                                ++count;
                            }
                        }
                        dst[row_off + c] = (int)(sum / count);
                    }

                    int c = vec_begin;
                    const int *row_m1 = src + (r - 1) * cols;
                    const int *row_0 = src + r * cols;
                    const int *row_p1 = src + (r + 1) * cols;

                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        vint32m1_t sumv = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl), vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl), vl);

                        vint32m1_t avgv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst + row_off + c), avgv, vl);

                        c += (int)vl;
                    }

                    for (int cc = vec_end; cc < c_end; ++cc) {
                        long sum = 0;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int ccc = cc + dc;
                                if (ccc < 0 || ccc >= cols) continue;
                                sum += src[rr * cols + ccc];
                                ++count;
                            }
                        }
                        dst[row_off + cc] = (int)(sum / count);
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        long sum = 0;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += src[rr * cols + cc];
                                ++count;
                            }
                        }
                        dst[row_off + c] = (int)(sum / count);
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row = dst + r * cols;
        for (int i = 1; i < cols; ++i) {
            int key = row[i];
            int j = i - 1;
            while (j >= 0 && row[j] > key) {
                row[j + 1] = row[j];
                --j;
            }
            row[j + 1] = key;
        }
    }
}
