/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2754
 * Dataset record id: teacher::codenet_65bc132dd433280d_variant_b::grounded_direct_v1
 * sample_id: codenet_65bc132dd433280d_variant_b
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
int count_weighted_column_subsets(const int *matrix, int rows, int cols, int pick, long long low, long long high) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || pick <= 0 || pick > cols || pick > 32) {
        return 0;
    }

    int selected[32];
    for (int i = 0; i < pick; ++i) {
        selected[i] = i;
    }

    int valid_count = 0;

    while (1) {
        long long score = 0;

        for (int r = 0; r < rows; ++r) {
            for (int t = 0; t < pick; ++t) {
                int c = selected[t];
                int center = matrix[r * cols + c];
                int left = (c > 0) ? matrix[r * cols + (c - 1)] : center;
                int right = (c + 1 < cols) ? matrix[r * cols + (c + 1)] : center;
                int up = (r > 0) ? matrix[(r - 1) * cols + c] : center;
                int down = (r + 1 < rows) ? matrix[(r + 1) * cols + c] : center;

                score += (long long)center * 3 + left + right + up + down;
            }
        }

        if (score >= low && score <= high) {
            ++valid_count;
        }

        int pos = pick - 1;
        while (pos >= 0 && selected[pos] == cols - pick + pos) {
            --pos;
        }
        if (pos < 0) {
            break;
        }

        ++selected[pos];
        for (int j = pos + 1; j < pick; ++j) {
            selected[j] = selected[j - 1] + 1;
        }
    }

    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_weighted_column_subsets(const int *matrix, int rows, int cols, int pick, long long low, long long high)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || pick <= 0 || pick > cols || pick > 32) {
        return 0;
    }

    int selected[32];
    for (int i = 0; i < pick; ++i) {
        selected[i] = i;
    }

    int valid_count = 0;
    const ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    while (1) {
        long long score = 0;

        for (int t = 0; t < pick; ++t) {
            int c = selected[t];
            int lc = (c > 0) ? (c - 1) : c;
            int rc = (c + 1 < cols) ? (c + 1) : c;

            if (rows == 1) {
                int center = matrix[c];
                int left = matrix[lc];
                int right = matrix[rc];
                score += (long long)center * 3 + left + right + center + center;
                continue;
            }

            {
                int center = matrix[c];
                int left = matrix[lc];
                int right = matrix[rc];
                int down = matrix[cols + c];
                score += (long long)center * 3 + left + right + center + down;
            }

            if (rows > 2) {
                size_t vlmax = __riscv_vsetvlmax_e32m1();
                vint32m1_t vz32 = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint64m2_t vacc = __riscv_vsext_vf2_i64m2(vz32, vlmax);

                size_t remaining = (size_t)(rows - 2);
                size_t vec_n = (remaining / vlmax) * vlmax;
                size_t step_elems = (size_t)cols * vlmax;

                const int32_t *p_center = (const int32_t *)(matrix + cols + c);
                const int32_t *p_left = (const int32_t *)(matrix + cols + lc);
                const int32_t *p_right = (const int32_t *)(matrix + cols + rc);
                const int32_t *p_up = (const int32_t *)(matrix + c);
                const int32_t *p_down = (const int32_t *)(matrix + 2 * cols + c);

                for (size_t done = 0; done < vec_n; done += vlmax) {
                    (void)__riscv_vsetvl_e32m1(vlmax);
                    vint32m1_t vcenter = __riscv_vlse32_v_i32m1(p_center, row_stride_bytes, vlmax);
                    vint32m1_t vleft = __riscv_vlse32_v_i32m1(p_left, row_stride_bytes, vlmax);
                    vint32m1_t vright = __riscv_vlse32_v_i32m1(p_right, row_stride_bytes, vlmax);
                    vint32m1_t vup = __riscv_vlse32_v_i32m1(p_up, row_stride_bytes, vlmax);
                    vint32m1_t vdown = __riscv_vlse32_v_i32m1(p_down, row_stride_bytes, vlmax);

                    vacc = __riscv_vwmacc_vx_i64m2(vacc, 3, vcenter, vlmax);
                    vacc = __riscv_vwadd_wv_i64m2(vacc, vleft, vlmax);
                    vacc = __riscv_vwadd_wv_i64m2(vacc, vright, vlmax);
                    vacc = __riscv_vwadd_wv_i64m2(vacc, vup, vlmax);
                    vacc = __riscv_vwadd_wv_i64m2(vacc, vdown, vlmax);

                    p_center += step_elems;
                    p_left += step_elems;
                    p_right += step_elems;
                    p_up += step_elems;
                    p_down += step_elems;
                }

                if (vec_n) {
                    size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
                    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl64);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl64);

                    int64_t sum_scalar = 0;
                    __riscv_vse64_v_i64m1(&sum_scalar, vred, (size_t)1);
                    score += (long long)sum_scalar;
                }

                for (int r = 1 + (int)vec_n; r < rows - 1; ++r) {
                    int base = r * cols;
                    int center = matrix[base + c];
                    int left = matrix[base + lc];
                    int right = matrix[base + rc];
                    int up = matrix[(r - 1) * cols + c];
                    int down = matrix[(r + 1) * cols + c];
                    score += (long long)center * 3 + left + right + up + down;
                }
            }

            {
                int r = rows - 1;
                int base = r * cols;
                int center = matrix[base + c];
                int left = matrix[base + lc];
                int right = matrix[base + rc];
                int up = matrix[(r - 1) * cols + c];
                score += (long long)center * 3 + left + right + up + center;
            }
        }

        if (score >= low && score <= high) {
            ++valid_count;
        }

        int pos = pick - 1;
        while (pos >= 0 && selected[pos] == cols - pick + pos) {
            --pos;
        }
        if (pos < 0) {
            break;
        }

        ++selected[pos];
        for (int j = pos + 1; j < pick; ++j) {
            selected[j] = selected[j - 1] + 1;
        }
    }

    return valid_count;
}
