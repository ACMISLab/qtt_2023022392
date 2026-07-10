/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4188
 * Dataset record id: teacher::codenet_a0a3dbdb5f965951_variant_b::grounded_direct_v1
 * sample_id: codenet_a0a3dbdb5f965951_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int matrix_neighbor_digit_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int i = 0;
    int total = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int local = 0;
            int r = i - 1;
            while (r <= i + 1) {
                if (r >= 0 && r < rows) {
                    int c = j - 1;
                    while (c <= j + 1) {
                        if (c >= 0 && c < cols) {
                            long long v = src[r][c];
                            if (v < 0) {
                                v = -v;
                            }
                            int digits = 1;
                            while (v >= 10) {
                                v /= 10;
                                ++digits;
                            }
                            local += digits;
                        }
                        ++c;
                    }
                }
                ++r;
            }
            dst[i][j] = local;
            total += local;
            ++j;
        }
        ++i;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_digit_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int total = 0;
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int digits_buf[rows][cols];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            long long v = src[i][j];
            if (v < 0) {
                v = -v;
            }
            int digits = 1;
            while (v >= 10) {
                v /= 10;
                ++digits;
            }
            digits_buf[i][j] = digits;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int local = 0;
                for (int r = i - 1; r <= i + 1; ++r) {
                    if (r < 0 || r >= rows) {
                        continue;
                    }
                    for (int c = j - 1; c <= j + 1; ++c) {
                        if (c < 0 || c >= cols) {
                            continue;
                        }
                        local += digits_buf[r][c];
                    }
                }
                dst[i][j] = local;
                total += local;
            }
        }
        return total;
    }

    for (int j = 0; j < cols; ++j) {
        int local_top = 0;
        for (int r = 0; r <= 1; ++r) {
            for (int c = j - 1; c <= j + 1; ++c) {
                if (c >= 0 && c < cols) {
                    local_top += digits_buf[r][c];
                }
            }
        }
        dst[0][j] = local_top;
        total += local_top;

        int local_bottom = 0;
        for (int r = rows - 2; r <= rows - 1; ++r) {
            for (int c = j - 1; c <= j + 1; ++c) {
                if (c >= 0 && c < cols) {
                    local_bottom += digits_buf[r][c];
                }
            }
        }
        dst[rows - 1][j] = local_bottom;
        total += local_bottom;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        int local_left = 0;
        for (int r = i - 1; r <= i + 1; ++r) {
            for (int c = 0; c <= 1; ++c) {
                local_left += digits_buf[r][c];
            }
        }
        dst[i][0] = local_left;
        total += local_left;

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            vint32m1_t t00 = __riscv_vle32_v_i32m1(&digits_buf[i - 1][j - 1], vl);
            vint32m1_t t01 = __riscv_vle32_v_i32m1(&digits_buf[i - 1][j], vl);
            vint32m1_t t02 = __riscv_vle32_v_i32m1(&digits_buf[i - 1][j + 1], vl);

            vint32m1_t t10 = __riscv_vle32_v_i32m1(&digits_buf[i][j - 1], vl);
            vint32m1_t t11 = __riscv_vle32_v_i32m1(&digits_buf[i][j], vl);
            vint32m1_t t12 = __riscv_vle32_v_i32m1(&digits_buf[i][j + 1], vl);

            vint32m1_t t20 = __riscv_vle32_v_i32m1(&digits_buf[i + 1][j - 1], vl);
            vint32m1_t t21 = __riscv_vle32_v_i32m1(&digits_buf[i + 1][j], vl);
            vint32m1_t t22 = __riscv_vle32_v_i32m1(&digits_buf[i + 1][j + 1], vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t00, t01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t22, vl);

            __riscv_vse32_v_i32m1(&dst[i][j], sum, vl);

            vtotal = __riscv_vadd_vv_i32m1_tu(vtotal, vtotal, sum, vl);

            j += (int)vl;
        }

        int local_right = 0;
        for (int r = i - 1; r <= i + 1; ++r) {
            for (int c = cols - 2; c <= cols - 1; ++c) {
                local_right += digits_buf[r][c];
            }
        }
        dst[i][cols - 1] = local_right;
        total += local_right;
    }

    vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(vtotal, zero, vlmax);
    int red_tmp[1];
    __riscv_vse32_v_i32m1(red_tmp, reduced, 1);
    total += red_tmp[0];

    return total;
}
