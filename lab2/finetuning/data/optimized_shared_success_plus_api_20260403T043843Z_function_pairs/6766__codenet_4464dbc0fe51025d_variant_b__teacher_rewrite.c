/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6766
 * Dataset record id: teacher::codenet_4464dbc0fe51025d_variant_b::grounded_direct_v1
 * sample_id: codenet_4464dbc0fe51025d_variant_b
 * split: val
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
int build_factorial_neighbor_map(const int *matrix, int rows, int cols, int *score)
{
    if (matrix == 0 || score == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int factorial_lut[10] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880};
    int marked_cells = 0;
    int r = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r_begin = (r > 0) ? (r - 1) : r;
            int r_end = (r + 1 < rows) ? (r + 1) : r;
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;
            int strong_neighbors = 0;
            int neighborhood_score = 0;
            int nr = r_begin;

            while (nr <= r_end) {
                int nc = c_begin;
                while (nc <= c_end) {
                    int value = matrix[nr * cols + nc];
                    int abs_value = (value < 0) ? -value : value;
                    int original = abs_value;
                    int digit_factorial_sum = 0;

                    if (abs_value == 0) {
                        digit_factorial_sum = factorial_lut[0];
                    } else {
                        while (abs_value != 0) {
                            digit_factorial_sum += factorial_lut[abs_value % 10];
                            abs_value /= 10;
                        }
                    }

                    if (digit_factorial_sum == original) {
                        strong_neighbors += 1;
                    }

                    neighborhood_score += digit_factorial_sum;
                    nc += 1;
                }
                nr += 1;
            }

            score[r * cols + c] = neighborhood_score + strong_neighbors;
            if (strong_neighbors >= 3) {
                marked_cells += 1;
            }
            c += 1;
        }
        r += 1;
    }

    return marked_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_factorial_neighbor_map(const int *matrix, int rows, int cols, int *score)
{
    if (matrix == 0 || score == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int factorial_lut[10] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880};
    size_t total = (size_t)rows * (size_t)cols;
    int factorial_sum[total];
    int strong_map[total];
    int out[total];
    int marked_cells = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int value = matrix[r * cols + c];
            int abs_value = (value < 0) ? -value : value;
            int original = abs_value;
            int digit_factorial_sum = 0;

            if (abs_value == 0) {
                digit_factorial_sum = factorial_lut[0];
            } else {
                while (abs_value != 0) {
                    digit_factorial_sum += factorial_lut[abs_value % 10];
                    abs_value /= 10;
                }
            }

            factorial_sum[r * cols + c] = digit_factorial_sum;
            strong_map[r * cols + c] = (digit_factorial_sum == original) ? 1 : 0;
        }
    }

    if (rows >= 3 && cols >= 3) {
        const size_t vl = __riscv_vsetvlmax_e32m1();
        vuint32m1_t vmark = __riscv_vmv_v_x_u32m1(0, vl);
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            for (; c + (int)vl <= cols - 1; c += (int)vl) {

                vint32m1_t acc_sum = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t acc_str = __riscv_vmv_v_x_i32m1(0, vl);

                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    const int *sbase = &factorial_sum[nr * cols + c];
                    vint32m1_t s_left = __riscv_vle32_v_i32m1((const int32_t *)(sbase - 1), vl);
                    vint32m1_t s_mid = __riscv_vle32_v_i32m1((const int32_t *)(sbase), vl);
                    vint32m1_t s_right = __riscv_vle32_v_i32m1((const int32_t *)(sbase + 1), vl);
                    vint32m1_t s_row = __riscv_vadd_vv_i32m1(s_left, s_mid, vl);
                    s_row = __riscv_vadd_vv_i32m1(s_row, s_right, vl);
                    acc_sum = __riscv_vadd_vv_i32m1(acc_sum, s_row, vl);

                    const int *tbase = &strong_map[nr * cols + c];
                    vint32m1_t t_left = __riscv_vle32_v_i32m1((const int32_t *)(tbase - 1), vl);
                    vint32m1_t t_mid = __riscv_vle32_v_i32m1((const int32_t *)(tbase), vl);
                    vint32m1_t t_right = __riscv_vle32_v_i32m1((const int32_t *)(tbase + 1), vl);
                    vint32m1_t t_row = __riscv_vadd_vv_i32m1(t_left, t_mid, vl);
                    t_row = __riscv_vadd_vv_i32m1(t_row, t_right, vl);
                    acc_str = __riscv_vadd_vv_i32m1(acc_str, t_row, vl);
                }

                vint32m1_t result = __riscv_vadd_vv_i32m1(acc_sum, acc_str, vl);
                __riscv_vse32_v_i32m1((int32_t *)&out[r * cols + c], result, vl);

                vbool32_t m3 = __riscv_vmsge_vx_i32m1_b32(acc_str, 3, vl);
                vmark = __riscv_vadd_vx_u32m1_m(m3, vmark, 1u, vl);
            }

            for (; c < cols - 1; ++c) {
                int strong_neighbors = 0;
                int neighborhood_score = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        int idx = nr * cols + nc;
                        neighborhood_score += factorial_sum[idx];
                        strong_neighbors += strong_map[idx];
                    }
                }

                out[r * cols + c] = neighborhood_score + strong_neighbors;
                if (strong_neighbors >= 3) {
                    marked_cells += 1;
                }
            }
        }

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vres = __riscv_vredsum_vs_u32m1_u32m1(vmark, vzero, vl);
        marked_cells += (int)__riscv_vmv_x_s_u32m1_u32(vres);
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1 && rows >= 3 && cols >= 3) {
                continue;
            }

            int r_begin = (r > 0) ? (r - 1) : r;
            int r_end = (r + 1 < rows) ? (r + 1) : r;
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;
            int strong_neighbors = 0;
            int neighborhood_score = 0;

            for (int nr = r_begin; nr <= r_end; ++nr) {
                for (int nc = c_begin; nc <= c_end; ++nc) {
                    int idx = nr * cols + nc;
                    neighborhood_score += factorial_sum[idx];
                    strong_neighbors += strong_map[idx];
                }
            }

            out[r * cols + c] = neighborhood_score + strong_neighbors;
            if (strong_neighbors >= 3) {
                marked_cells += 1;
            }
        }
    }

    size_t i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&out[i], vl);
        __riscv_vse32_v_i32m1((int32_t *)&score[i], v, vl);
        i += vl;
    }

    return marked_cells;
}
