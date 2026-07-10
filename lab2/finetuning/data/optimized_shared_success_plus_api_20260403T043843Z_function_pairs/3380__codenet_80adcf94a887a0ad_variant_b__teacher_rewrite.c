/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3380
 * Dataset record id: teacher::codenet_80adcf94a887a0ad_variant_b::grounded_direct_v1
 * sample_id: codenet_80adcf94a887a0ad_variant_b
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
void merge_sparse_updates_with_neighborhood(
    const int *a_row, const int *a_col, const float *a_val, int a_len,
    const int *b_row, const int *b_col, const float *b_val, int b_len,
    int rows, int cols,
    float *grid, float *neighbor_sum)
{
    if (rows <= 0 || cols <= 0 || grid == 0 || neighbor_sum == 0) {
        return;
    }

    int total = rows * cols;
    int k = 0;
    while (k < total) {
        grid[k] = 0.0f;
        neighbor_sum[k] = 0.0f;
        k++;
    }

    int i = 0;
    int j = 0;
    while (i < a_len && j < b_len) {
        int idx_a = a_row[i] * cols + a_col[i];
        int idx_b = b_row[j] * cols + b_col[j];

        if (idx_a < idx_b) {
            if (a_row[i] >= 0 && a_row[i] < rows && a_col[i] >= 0 && a_col[i] < cols) {
                grid[idx_a] += a_val[i];
            }
            i++;
        } else if (idx_a > idx_b) {
            if (b_row[j] >= 0 && b_row[j] < rows && b_col[j] >= 0 && b_col[j] < cols) {
                grid[idx_b] += b_val[j];
            }
            j++;
        } else {
            if (a_row[i] >= 0 && a_row[i] < rows && a_col[i] >= 0 && a_col[i] < cols) {
                grid[idx_a] += a_val[i];
            }
            if (b_row[j] >= 0 && b_row[j] < rows && b_col[j] >= 0 && b_col[j] < cols) {
                grid[idx_b] += b_val[j];
            }
            i++;
            j++;
        }
    }

    while (i < a_len) {
        int r = a_row[i];
        int c = a_col[i];
        if (r >= 0 && r < rows && c >= 0 && c < cols) {
            grid[r * cols + c] += a_val[i];
        }
        i++;
    }

    while (j < b_len) {
        int r = b_row[j];
        int c = b_col[j];
        if (r >= 0 && r < rows && c >= 0 && c < cols) {
            grid[r * cols + c] += b_val[j];
        }
        j++;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int base = r * cols + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                neighbor_sum[base] = grid[base];
            } else {
                float s = 0.0f;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    int row_off = rr * cols;
                    while (cc <= c + 1) {
                        s += grid[row_off + cc];
                        cc++;
                    }
                    rr++;
                }
                neighbor_sum[base] = s;
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_sparse_updates_with_neighborhood(const int *a_row, const int *a_col, const float *a_val, int a_len, const int *b_row, const int *b_col, const float *b_val, int b_len, int rows, int cols, float *grid, float *neighbor_sum)
{
    if (rows <= 0 || cols <= 0 || grid == 0 || neighbor_sum == 0) {
        return;
    }

    int total = rows * cols;
    int k = 0;
    while (k < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - k));
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(grid + k, vzero, vl);
        __riscv_vse32_v_f32m1(neighbor_sum + k, vzero, vl);

        k += (int)vl;
    }

    int i = 0;
    int j = 0;
    while (i < a_len && j < b_len) {
        int idx_a = a_row[i] * cols + a_col[i];
        int idx_b = b_row[j] * cols + b_col[j];

        if (idx_a < idx_b) {
            if (a_row[i] >= 0 && a_row[i] < rows && a_col[i] >= 0 && a_col[i] < cols) {
                grid[idx_a] += a_val[i];
            }
            i++;
        } else if (idx_a > idx_b) {
            if (b_row[j] >= 0 && b_row[j] < rows && b_col[j] >= 0 && b_col[j] < cols) {
                grid[idx_b] += b_val[j];
            }
            j++;
        } else {
            if (a_row[i] >= 0 && a_row[i] < rows && a_col[i] >= 0 && a_col[i] < cols) {
                grid[idx_a] += a_val[i];
            }
            if (b_row[j] >= 0 && b_row[j] < rows && b_col[j] >= 0 && b_col[j] < cols) {
                grid[idx_b] += b_val[j];
            }
            i++;
            j++;
        }
    }

    while (i < a_len) {
        int r = a_row[i];
        int c = a_col[i];
        if (r >= 0 && r < rows && c >= 0 && c < cols) {
            grid[r * cols + c] += a_val[i];
        }
        i++;
    }

    while (j < b_len) {
        int r = b_row[j];
        int c = b_col[j];
        if (r >= 0 && r < rows && c >= 0 && c < cols) {
            grid[r * cols + c] += b_val[j];
        }
        j++;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;

        if (r == 0 || r == rows - 1 || cols <= 2) {
            int c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(grid + base + c, vl);
                __riscv_vse32_v_f32m1(neighbor_sum + base + c, v, vl);
                c += (int)vl;
            }
        } else {
            neighbor_sum[base] = grid[base];
            neighbor_sum[base + cols - 1] = grid[base + cols - 1];

            const float *row_m = grid + (r - 1) * cols;
            const float *row_0 = grid + r * cols;
            const float *row_p = grid + (r + 1) * cols;

            int c = 1;
            while (c < cols - 1) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)((cols - 1) - c));

                vfloat32m1_t um1 = __riscv_vle32_v_f32m1(row_m + c - 1, vl);
                vfloat32m1_t u00 = __riscv_vle32_v_f32m1(row_m + c, vl);
                vfloat32m1_t up1 = __riscv_vle32_v_f32m1(row_m + c + 1, vl);

                vfloat32m1_t mm1 = __riscv_vle32_v_f32m1(row_0 + c - 1, vl);
                vfloat32m1_t m00 = __riscv_vle32_v_f32m1(row_0 + c, vl);
                vfloat32m1_t mp1 = __riscv_vle32_v_f32m1(row_0 + c + 1, vl);

                vfloat32m1_t dm1 = __riscv_vle32_v_f32m1(row_p + c - 1, vl);
                vfloat32m1_t d00 = __riscv_vle32_v_f32m1(row_p + c, vl);
                vfloat32m1_t dp1 = __riscv_vle32_v_f32m1(row_p + c + 1, vl);

                vfloat32m1_t s0 = __riscv_vfadd_vv_f32m1(um1, u00, vl);
                s0 = __riscv_vfadd_vv_f32m1(s0, up1, vl);

                vfloat32m1_t s1 = __riscv_vfadd_vv_f32m1(mm1, m00, vl);
                s1 = __riscv_vfadd_vv_f32m1(s1, mp1, vl);

                vfloat32m1_t s2 = __riscv_vfadd_vv_f32m1(dm1, d00, vl);
                s2 = __riscv_vfadd_vv_f32m1(s2, dp1, vl);

                vfloat32m1_t s = __riscv_vfadd_vv_f32m1(s0, s1, vl);
                s = __riscv_vfadd_vv_f32m1(s, s2, vl);

                __riscv_vse32_v_f32m1(neighbor_sum + base + c, s, vl);
                c += (int)vl;
            }
        }

        r++;
    }
}
