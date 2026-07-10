/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7003
 * Dataset record id: teacher::codenet_a68756c135775bed_variant_b::grounded_direct_v1
 * sample_id: codenet_a68756c135775bed_variant_b
 * split: val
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
int count_submatrices_equal_sum(int rows, int cols, const int matrix[rows][cols], int max_h, int max_w, int q) {
    if (rows <= 0 || cols <= 0 || max_h <= 0 || max_w <= 0) {
        return 0;
    }

    if (max_h > rows) {
        max_h = rows;
    }
    if (max_w > cols) {
        max_w = cols;
    }

    long long prefix[rows + 1][cols + 1];
    for (int i = 0; i <= rows; ++i) {
        prefix[i][0] = 0;
    }
    for (int j = 0; j <= cols; ++j) {
        prefix[0][j] = 0;
    }

    for (int i = 1; i <= rows; ++i) {
        long long row_acc = 0;
        for (int j = 1; j <= cols; ++j) {
            row_acc += matrix[i - 1][j - 1];
            prefix[i][j] = prefix[i - 1][j] + row_acc;
        }
    }

    int res = 0;
    for (int h = 1; h <= max_h; ++h) {
        for (int w = 1; w <= max_w; ++w) {
            for (int r = 0; r + h <= rows; ++r) {
                int r2 = r + h;
                for (int c = 0; c + w <= cols; ++c) {
                    int c2 = c + w;
                    long long sum = prefix[r2][c2] - prefix[r][c2] - prefix[r2][c] + prefix[r][c];
                    if (sum == (long long)q) {
                        res += 1;
                    }
                }
            }
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_submatrices_equal_sum(int rows, int cols, const int matrix[rows][cols], int max_h, int max_w, int q)
{
    if (rows <= 0 || cols <= 0 || max_h <= 0 || max_w <= 0) {
        return 0;
    }
    if (max_h > rows) {
        max_h = rows;
    }
    if (max_w > cols) {
        max_w = cols;
    }

    int res = 0;
    long long q64 = (long long)q;

    for (int h = 1; h <= max_h; ++h) {
        for (int w = 1; w <= max_w; ++w) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);

            for (int r = 0; r + h <= rows; ++r) {
                for (int c = 0; c + w <= cols; ++c) {
                    vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);
                    for (int rr = r; rr < r + h; ++rr) {
                        const int *p = &matrix[rr][c];
                        int rem = w;
                        while (rem > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                            vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
                            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
                            vacc64 = __riscv_vadd_vv_i64m2(vacc64, v64, vl);
                            p += (int)vl;
                            rem -= (int)vl;
                        }
                    }
                    vint64m1_t vsum64 = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vzero64, vlmax);
                    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum64);
                    if (sum == q64) {
                        res += 1;
                    }
                }
            }
        }
    }

    return res;
}
