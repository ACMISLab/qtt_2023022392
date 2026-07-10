/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1738
 * Dataset record id: teacher::codenet_3e5d8eedbecffb4b_variant_b::grounded_direct_v1
 * sample_id: codenet_3e5d8eedbecffb4b_variant_b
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
int blockwise_neighbor_accumulate(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    int delta_sum = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    const int block_h = 4;
    const int block_w = 8;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * src_stride;
                int *out_row = dst + r * dst_stride;

                for (int c = bc; c < c_end; ++c) {
                    int center = row[c];
                    int sum = center;

                    if (r > 0) {
                        sum += src[(r - 1) * src_stride + c];
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * src_stride + c];
                    }
                    if (c > 0) {
                        sum += row[c - 1];
                    }
                    if (c + 1 < cols) {
                        sum += row[c + 1];
                    }
                    if (r > 0 && c > 0) {
                        sum += src[(r - 1) * src_stride + (c - 1)];
                    }
                    if (r > 0 && c + 1 < cols) {
                        sum += src[(r - 1) * src_stride + (c + 1)];
                    }
                    if (r + 1 < rows && c > 0) {
                        sum += src[(r + 1) * src_stride + (c - 1)];
                    }
                    if (r + 1 < rows && c + 1 < cols) {
                        sum += src[(r + 1) * src_stride + (c + 1)];
                    }

                    out_row[c] = sum;
                    delta_sum += (sum - center);
                }
            }
        }
    }

    return delta_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_neighbor_accumulate(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    int delta_sum = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    const int block_h = 4;
    const int block_w = 8;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)block_w);
    vint64m2_t v_delta_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * src_stride;
                int *out_row = dst + r * dst_stride;
                int c = bc;

                if (r > 0 && r + 1 < rows && cols > 2) {
                    const int *row_up = src + (r - 1) * src_stride;
                    const int *row_down = src + (r + 1) * src_stride;
                    int c_vec_start = bc > 0 ? bc : 1;
                    if (c_vec_start < 1) {
                        c_vec_start = 1;
                    }
                    int c_vec_end = c_end < (cols - 1) ? c_end : (cols - 1);

                    for (; c < c_vec_start; ++c) {
                        int center = row[c];
                        int sum = center;

                        if (r > 0) sum += src[(r - 1) * src_stride + c];
                        if (r + 1 < rows) sum += src[(r + 1) * src_stride + c];
                        if (c > 0) sum += row[c - 1];
                        if (c + 1 < cols) sum += row[c + 1];
                        if (r > 0 && c > 0) sum += src[(r - 1) * src_stride + (c - 1)];
                        if (r > 0 && c + 1 < cols) sum += src[(r - 1) * src_stride + (c + 1)];
                        if (r + 1 < rows && c > 0) sum += src[(r + 1) * src_stride + (c - 1)];
                        if (r + 1 < rows && c + 1 < cols) sum += src[(r + 1) * src_stride + (c + 1)];

                        out_row[c] = sum;
                        delta_sum += (sum - center);
                    }

                    c = c_vec_start;
                    while (c < c_vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_vec_end - c));

                        vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                        vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                        vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(row_down + c), vl);
                        vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                        vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);
                        vint32m1_t v_ul = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
                        vint32m1_t v_ur = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);
                        vint32m1_t v_dl = __riscv_vle32_v_i32m1((const int32_t *)(row_down + c - 1), vl);
                        vint32m1_t v_dr = __riscv_vle32_v_i32m1((const int32_t *)(row_down + c + 1), vl);

                        vint32m1_t v_neigh = __riscv_vadd_vv_i32m1(v_up, v_down, vl);
                        v_neigh = __riscv_vadd_vv_i32m1(v_neigh, v_left, vl);
                        v_neigh = __riscv_vadd_vv_i32m1(v_neigh, v_right, vl);
                        v_neigh = __riscv_vadd_vv_i32m1(v_neigh, v_ul, vl);
                        v_neigh = __riscv_vadd_vv_i32m1(v_neigh, v_ur, vl);
                        v_neigh = __riscv_vadd_vv_i32m1(v_neigh, v_dl, vl);
                        v_neigh = __riscv_vadd_vv_i32m1(v_neigh, v_dr, vl);

                        vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_neigh, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(out_row + c), v_sum, vl);

                        vint64m2_t v_neigh_w = __riscv_vwadd_vx_i64m2(v_neigh, 0, vl);
                        v_delta_acc = __riscv_vadd_vv_i64m2(v_delta_acc, v_neigh_w, vl);

                        c += (int)vl;
                    }
                }

                for (; c < c_end; ++c) {
                    int center = row[c];
                    int sum = center;

                    if (r > 0) {
                        sum += src[(r - 1) * src_stride + c];
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * src_stride + c];
                    }
                    if (c > 0) {
                        sum += row[c - 1];
                    }
                    if (c + 1 < cols) {
                        sum += row[c + 1];
                    }
                    if (r > 0 && c > 0) {
                        sum += src[(r - 1) * src_stride + (c - 1)];
                    }
                    if (r > 0 && c + 1 < cols) {
                        sum += src[(r - 1) * src_stride + (c + 1)];
                    }
                    if (r + 1 < rows && c > 0) {
                        sum += src[(r + 1) * src_stride + (c - 1)];
                    }
                    if (r + 1 < rows && c + 1 < cols) {
                        sum += src[(r + 1) * src_stride + (c + 1)];
                    }

                    out_row[c] = sum;
                    delta_sum += (sum - center);
                }
            }
        }
    }

    vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(v_delta_acc, acc0, vlmax);
    int64_t vec_sum = 0;
    __riscv_vse64_v_i64m1(&vec_sum, vtotal, (size_t)1);
    delta_sum += (int)vec_sum;

    return delta_sum;
}
