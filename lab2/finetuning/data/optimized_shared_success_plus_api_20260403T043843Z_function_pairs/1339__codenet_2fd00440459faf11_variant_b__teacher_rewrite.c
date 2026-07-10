/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1339
 * Dataset record id: teacher::codenet_2fd00440459faf11_variant_b::grounded_direct_v1
 * sample_id: codenet_2fd00440459faf11_variant_b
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
int evaluate_matrix_split_pattern(const int *matrix, int rows, int cols, int split_col, int *row_state, int *split_band_sum) {
    int valid_count = 0;

    if (!matrix || !row_state || !split_band_sum) {
        return 0;
    }
    if (rows <= 0 || cols <= 1 || split_col <= 0 || split_col >= cols) {
        for (int i = 0; i < rows; ++i) {
            row_state[i] = 0;
            split_band_sum[i] = 0;
        }
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        int left_ok = 1;
        int right_ok = 1;
        int base = i * cols;

        for (int j = 0; j < split_col - 1; ++j) {
            if (matrix[base + j] > matrix[base + j + 1]) {
                left_ok = 0;
                break;
            }
        }

        for (int j = split_col; j < cols - 1; ++j) {
            if (matrix[base + j] > matrix[base + j + 1]) {
                right_ok = 0;
                break;
            }
        }

        row_state[i] = (left_ok && right_ok) ? 1 : 0;

        int band_sum = 0;
        for (int r = i - 1; r <= i + 1; ++r) {
            if (r < 0 || r >= rows) {
                continue;
            }
            for (int c = split_col - 1; c <= split_col + 1; ++c) {
                if (c < 0 || c >= cols) {
                    continue;
                }
                band_sum += matrix[r * cols + c];
            }
        }
        split_band_sum[i] = band_sum;

        if (row_state[i]) {
            ++valid_count;
        }
    }

    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_matrix_split_pattern(const int *matrix, int rows, int cols, int split_col, int *row_state, int *split_band_sum)
{
    int valid_count = 0;

    if (!matrix || !row_state || !split_band_sum) {
        return 0;
    }

    if (rows <= 0 || cols <= 1 || split_col <= 0 || split_col >= cols) {
        int i = 0;
        while (i < rows) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row_state + i), z, vl);
            __riscv_vse32_v_i32m1((int32_t *)(split_band_sum + i), z, vl);
            i += (int)vl;
        }
        return 0;
    }

    const int32_t *m32 = (const int32_t *)matrix;

    for (int i = 0; i < rows; ++i) {
        int left_ok = 1;
        int right_ok = 1;
        const int32_t *rowp = m32 + (ptrdiff_t)i * cols;

        int j = 0;
        const int left_pairs = split_col - 1;
        while (j < left_pairs) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(left_pairs - j));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(rowp + j, vl);
            vint32m1_t vnxt = __riscv_vle32_v_i32m1(rowp + j + 1, vl);
            vbool32_t viol = __riscv_vmsgt_vv_i32m1_b32(vcur, vnxt, vl);
            if (__riscv_vcpop_m_b32(viol, vl) != 0) {
                left_ok = 0;
                break;
            }
            j += (int)vl;
        }

        j = split_col;
        const int right_end = cols - 1;
        while (j < right_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(right_end - j));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(rowp + j, vl);
            vint32m1_t vnxt = __riscv_vle32_v_i32m1(rowp + j + 1, vl);
            vbool32_t viol = __riscv_vmsgt_vv_i32m1_b32(vcur, vnxt, vl);
            if (__riscv_vcpop_m_b32(viol, vl) != 0) {
                right_ok = 0;
                break;
            }
            j += (int)vl;
        }

        row_state[i] = (left_ok && right_ok) ? 1 : 0;

        int band_sum = 0;
        const int start_c = split_col - 1;
        int end_c = split_col + 1;
        if (end_c >= cols) end_c = cols - 1;
        const int len = end_c - start_c + 1;

        for (int r = i - 1; r <= i + 1; ++r) {
            if (r < 0 || r >= rows) {
                continue;
            }
            const int32_t *bp = m32 + (ptrdiff_t)r * cols + start_c;
            for (int c = 0; c < len; ++c) {
                band_sum += (int)bp[c];
            }
        }

        split_band_sum[i] = band_sum;

        if (row_state[i]) {
            ++valid_count;
        }
    }

    return valid_count;
}
