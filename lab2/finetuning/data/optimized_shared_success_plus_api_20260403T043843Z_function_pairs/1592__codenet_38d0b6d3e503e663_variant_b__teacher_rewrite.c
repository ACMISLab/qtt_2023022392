/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1592
 * Dataset record id: teacher::codenet_38d0b6d3e503e663_variant_b::grounded_direct_v1
 * sample_id: codenet_38d0b6d3e503e663_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void rowwise_sort_block_neighborhood_sum(const float *input, float *sorted_rows, float *neighbor_sum, int rows, int cols, int start_row, int end_row) {
    if (!input || !sorted_rows || !neighbor_sum || rows <= 0 || cols <= 0) {
        return;
    }

    if (start_row < 0) {
        start_row = 0;
    }
    if (end_row > rows) {
        end_row = rows;
    }
    if (start_row >= end_row) {
        return;
    }

    for (int r = start_row; r < end_row; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            sorted_rows[base + c] = input[base + c];
        }

        for (int c = 1; c < cols; ++c) {
            float temp = sorted_rows[base + c];
            int j = c;
            while (j > 0 && temp < sorted_rows[base + j - 1]) {
                sorted_rows[base + j] = sorted_rows[base + j - 1];
                --j;
            }
            sorted_rows[base + j] = temp;
        }
    }

    const int tile_r = 4;
    const int tile_c = 8;

    for (int rb = start_row; rb < end_row; rb += tile_r) {
        int r_end = rb + tile_r;
        if (r_end > end_row) {
            r_end = end_row;
        }

        for (int cb = 0; cb < cols; cb += tile_c) {
            int c_end = cb + tile_c;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int r0 = (r > start_row) ? (r - 1) : start_row;
                int r1 = (r + 1 < end_row) ? (r + 1) : (end_row - 1);

                for (int c = cb; c < c_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : 0;
                    int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
                    float acc = 0.0f;

                    for (int rr = r0; rr <= r1; ++rr) {
                        int nbase = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            acc += sorted_rows[nbase + cc];
                        }
                    }

                    neighbor_sum[r * cols + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rowwise_sort_block_neighborhood_sum(const float *input, float *sorted_rows, float *neighbor_sum, int rows, int cols, int start_row, int end_row)
{
    if (!input || !sorted_rows || !neighbor_sum || rows <= 0 || cols <= 0) {
        return;
    }

    if (start_row < 0) {
        start_row = 0;
    }
    if (end_row > rows) {
        end_row = rows;
    }
    if (start_row >= end_row) {
        return;
    }

    for (int r = start_row; r < end_row; ++r) {
        int base = r * cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(input + base + c, vl);
            __riscv_vse32_v_f32m1(sorted_rows + base + c, v, vl);
            c += (int)vl;
        }

        for (int i = 1; i < cols; ++i) {
            float temp = sorted_rows[base + i];
            int j = i;
            while (j > 0 && temp < sorted_rows[base + j - 1]) {
                sorted_rows[base + j] = sorted_rows[base + j - 1];
                --j;
            }
            sorted_rows[base + j] = temp;
        }
    }

    if (cols == 1) {
        for (int r = start_row; r < end_row; ++r) {
            int r0 = (r > start_row) ? (r - 1) : start_row;
            int r1 = (r + 1 < end_row) ? (r + 1) : (end_row - 1);
            float acc = 0.0f;
            for (int rr = r0; rr <= r1; ++rr) {
                acc += sorted_rows[rr * cols];
            }
            neighbor_sum[r * cols] = acc;
        }
        return;
    }

    for (int r = start_row; r < end_row; ++r) {
        int r0 = (r > start_row) ? (r - 1) : start_row;
        int r1 = (r + 1 < end_row) ? (r + 1) : (end_row - 1);

        {
            float acc = 0.0f;
            for (int rr = r0; rr <= r1; ++rr) {
                int nbase = rr * cols;
                acc += sorted_rows[nbase + 0];
                acc += sorted_rows[nbase + 1];
            }
            neighbor_sum[r * cols + 0] = acc;
        }

        {
            float acc = 0.0f;
            int c_last = cols - 1;
            for (int rr = r0; rr <= r1; ++rr) {
                int nbase = rr * cols;
                acc += sorted_rows[nbase + c_last - 1];
                acc += sorted_rows[nbase + c_last];
            }
            neighbor_sum[r * cols + c_last] = acc;
        }

        if (cols >= 3) {
            const float *p0 = sorted_rows + r0 * cols;
            const float *p1 = p0 + cols;
            const float *p2 = p1 + cols;

            int span = r1 - r0;
            int c = 1;
            int out_base = r * cols;

            if (span >= 2) {
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                    vfloat32m1_t l0 = __riscv_vle32_v_f32m1(p0 + (c - 1), vl);
                    vfloat32m1_t m0 = __riscv_vle32_v_f32m1(p0 + c, vl);
                    vfloat32m1_t r0v = __riscv_vle32_v_f32m1(p0 + (c + 1), vl);
                    vfloat32m1_t accv = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(l0, m0, vl), r0v, vl);

                    vfloat32m1_t l1 = __riscv_vle32_v_f32m1(p1 + (c - 1), vl);
                    vfloat32m1_t m1 = __riscv_vle32_v_f32m1(p1 + c, vl);
                    vfloat32m1_t r1v = __riscv_vle32_v_f32m1(p1 + (c + 1), vl);
                    accv = __riscv_vfadd_vv_f32m1(accv, __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(l1, m1, vl), r1v, vl), vl);

                    vfloat32m1_t l2 = __riscv_vle32_v_f32m1(p2 + (c - 1), vl);
                    vfloat32m1_t m2 = __riscv_vle32_v_f32m1(p2 + c, vl);
                    vfloat32m1_t r2v = __riscv_vle32_v_f32m1(p2 + (c + 1), vl);
                    accv = __riscv_vfadd_vv_f32m1(accv, __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(l2, m2, vl), r2v, vl), vl);

                    __riscv_vse32_v_f32m1(neighbor_sum + out_base + c, accv, vl);
                    c += (int)vl;
                }
            } else if (span >= 1) {
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                    vfloat32m1_t l0 = __riscv_vle32_v_f32m1(p0 + (c - 1), vl);
                    vfloat32m1_t m0 = __riscv_vle32_v_f32m1(p0 + c, vl);
                    vfloat32m1_t r0v = __riscv_vle32_v_f32m1(p0 + (c + 1), vl);
                    vfloat32m1_t accv = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(l0, m0, vl), r0v, vl);

                    vfloat32m1_t l1 = __riscv_vle32_v_f32m1(p1 + (c - 1), vl);
                    vfloat32m1_t m1 = __riscv_vle32_v_f32m1(p1 + c, vl);
                    vfloat32m1_t r1v = __riscv_vle32_v_f32m1(p1 + (c + 1), vl);
                    accv = __riscv_vfadd_vv_f32m1(accv, __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(l1, m1, vl), r1v, vl), vl);

                    __riscv_vse32_v_f32m1(neighbor_sum + out_base + c, accv, vl);
                    c += (int)vl;
                }
            } else {
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                    vfloat32m1_t l0 = __riscv_vle32_v_f32m1(p0 + (c - 1), vl);
                    vfloat32m1_t m0 = __riscv_vle32_v_f32m1(p0 + c, vl);
                    vfloat32m1_t r0v = __riscv_vle32_v_f32m1(p0 + (c + 1), vl);
                    vfloat32m1_t accv = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(l0, m0, vl), r0v, vl);

                    __riscv_vse32_v_f32m1(neighbor_sum + out_base + c, accv, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
