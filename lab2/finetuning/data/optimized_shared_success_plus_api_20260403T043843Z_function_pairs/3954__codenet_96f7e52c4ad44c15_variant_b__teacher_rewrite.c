/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3954
 * Dataset record id: teacher::codenet_96f7e52c4ad44c15_variant_b::grounded_direct_v1
 * sample_id: codenet_96f7e52c4ad44c15_variant_b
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
int matrixNeighborhoodRank(const int *matrix, int rows, int cols, int stride, int *rowScores) {
    if (matrix == 0 || rowScores == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int strongCells = 0;
        for (int c = 0; c < cols; ++c) {
            int neighborhoodSum = 0;
            int neighborhoodCount = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    neighborhoodSum += matrix[rr * stride + cc];
                    neighborhoodCount += 1;
                }
            }

            if (neighborhoodSum >= neighborhoodCount * matrix[r * stride + c]) {
                strongCells += 1;
            }
        }
        rowScores[r] = strongCells;
    }

    for (int i = 1; i < rows; ++i) {
        int key = rowScores[i];
        int j = i - 1;
        while (j >= 0 && rowScores[j] > key) {
            rowScores[j + 1] = rowScores[j];
            --j;
        }
        rowScores[j + 1] = key;
    }

    for (int i = 0; i < rows; ++i) {
        if (rowScores[rows - 1 - i] <= i) {
            return i;
        }
    }

    return rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrixNeighborhoodRank(const int *matrix, int rows, int cols, int stride, int *rowScores)
{
    if (matrix == 0 || rowScores == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int strongCells = 0;

        if (r > 0 && r + 1 < rows && cols >= 3) {
            const int *row_prev = matrix + (r - 1) * stride;
            const int *row_cur = matrix + r * stride;
            const int *row_next = matrix + (r + 1) * stride;

            {
                int sum = row_prev[0] + row_prev[1] + row_cur[0] + row_cur[1] + row_next[0] + row_next[1];
                if (sum >= 6 * row_cur[0]) {
                    strongCells += 1;
                }
            }

            int c = 1;
            size_t vl0 = __riscv_vsetvl_e32m1((size_t)(cols - 2));
            vuint32m1_t count_vec = __riscv_vmv_v_x_u32m1(0, vl0);
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t p_l = __riscv_vle32_v_i32m1(row_prev + (c - 1), vl);
                vint32m1_t p_m = __riscv_vle32_v_i32m1(row_prev + c, vl);
                vint32m1_t p_r = __riscv_vle32_v_i32m1(row_prev + (c + 1), vl);

                vint32m1_t c_l = __riscv_vle32_v_i32m1(row_cur + (c - 1), vl);
                vint32m1_t c_m = __riscv_vle32_v_i32m1(row_cur + c, vl);
                vint32m1_t c_r = __riscv_vle32_v_i32m1(row_cur + (c + 1), vl);

                vint32m1_t n_l = __riscv_vle32_v_i32m1(row_next + (c - 1), vl);
                vint32m1_t n_m = __riscv_vle32_v_i32m1(row_next + c, vl);
                vint32m1_t n_r = __riscv_vle32_v_i32m1(row_next + (c + 1), vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p_l, p_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_r, vl);

                vint32m1_t thr = __riscv_vmul_vx_i32m1(c_m, 9, vl);
                vbool32_t ge = __riscv_vmsge_vv_i32m1_b32(sum, thr, vl);

                count_vec = __riscv_vadd_vx_u32m1_m(ge, count_vec, 1, vl);

                c += (int)vl;
            }

            vuint32m1_t red =
                __riscv_vredsum_vs_u32m1_u32m1(count_vec, __riscv_vmv_v_x_u32m1(0, vl0), vl0);
            strongCells += (int)__riscv_vmv_x_s_u32m1_u32(red);

            {
                int last = cols - 1;
                int sum = row_prev[last] + row_prev[last - 1] + row_cur[last] + row_cur[last - 1] +
                          row_next[last] + row_next[last - 1];
                if (sum >= 6 * row_cur[last]) {
                    strongCells += 1;
                }
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                int neighborhoodSum = 0;
                int neighborhoodCount = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    const int *rowp = matrix + rr * stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }
                        neighborhoodSum += rowp[cc];
                        neighborhoodCount += 1;
                    }
                }

                if (neighborhoodSum >= neighborhoodCount * matrix[r * stride + c]) {
                    strongCells += 1;
                }
            }
        }

        rowScores[r] = strongCells;
    }

    int *freq = (int *)calloc((size_t)cols + 1, sizeof(int));
    if (freq) {
        for (int i = 0; i < rows; ++i) {
            int v = rowScores[i];
            if ((unsigned)v <= (unsigned)cols) {
                freq[v] += 1;
            }
        }
        int out = 0;
        for (int v = 0; v <= cols; ++v) {
            int count = freq[v];
            for (int k = 0; k < count; ++k) {
                rowScores[out++] = v;
            }
        }
        free(freq);
    } else {
        for (int i = 1; i < rows; ++i) {
            int key = rowScores[i];
            int j = i - 1;
            while (j >= 0 && rowScores[j] > key) {
                rowScores[j + 1] = rowScores[j];
                --j;
            }
            rowScores[j + 1] = key;
        }
    }

    for (int i = 0; i < rows; ++i) {
        if (rowScores[rows - 1 - i] <= i) {
            return i;
        }
    }

    return rows;
}
