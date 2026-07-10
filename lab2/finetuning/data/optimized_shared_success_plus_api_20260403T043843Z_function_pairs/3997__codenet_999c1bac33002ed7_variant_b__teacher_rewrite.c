/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3997
 * Dataset record id: teacher::codenet_999c1bac33002ed7_variant_b::grounded_direct_v1
 * sample_id: codenet_999c1bac33002ed7_variant_b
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
int max_3x3_window_sum(const int *matrix, int rows, int cols, int stride)
{
    int i, j, r, c;
    int max_sum = 0;
    int initialized = 0;

    if (!matrix || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (i = 1; i < rows - 1; ++i) {
        for (j = 1; j < cols - 1; ++j) {
            const int *block = matrix + (i - 1) * stride + (j - 1);
            int sum = 0;

            for (r = 0; r < 3; ++r) {
                const int *row_ptr = block + r * stride;
                for (c = 0; c < 3; ++c) {
                    sum += row_ptr[c];
                }
            }

            if (!initialized || sum > max_sum) {
                max_sum = sum;
                initialized = 1;
            }
        }
    }

    return max_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_3x3_window_sum(const int *matrix, int rows, int cols, int stride)
{
    if (!matrix || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    const int out_cols = cols - 2;
    const int min_init = (int)(-2147483647 - 1);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)out_cols);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(min_init, vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        const int *row0 = matrix + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride;
        const int *row1 = matrix + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *row2 = matrix + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride;

        for (int j = 0; j < out_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - j));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j + 1), vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j + 2), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j + 1), vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j + 2), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + j), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + j + 1), vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + j + 2), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v22, vl);

            vmax = __riscv_vmax_vv_i32m1(vmax, sum, vl);
            j += (int)vl;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(min_init, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
