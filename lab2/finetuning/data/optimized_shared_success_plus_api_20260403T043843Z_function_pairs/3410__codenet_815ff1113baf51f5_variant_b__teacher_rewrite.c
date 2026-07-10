/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3410
 * Dataset record id: teacher::codenet_815ff1113baf51f5_variant_b::grounded_direct_v1
 * sample_id: codenet_815ff1113baf51f5_variant_b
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
int accumulate_block_frontiers(const int *mat, int rows, int cols, int start_size, int budget, int max_layers, int *layer_sums)
{
    if (!mat || !layer_sums || rows <= 0 || cols <= 0 || start_size <= 0 || max_layers <= 0) return 0;
    if (start_size > budget || max_layers > rows + cols) return 0;
    if (start_size > 9) return 0;

    int qualified = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int t = 0;
            int layers = 0;

            for (int size = start_size; t + size <= budget && size < 10; ++size) {
                if (r + size > rows || c + size > cols) break;

                int bottom = r + size - 1;
                int right = c + size - 1;

                for (int j = c; j <= right; ++j) {
                    t += mat[bottom * cols + j];
                }
                for (int i = r; i < bottom; ++i) {
                    t += mat[i * cols + right];
                }

                ++layers;
                if (layers >= max_layers) break;
            }

            layer_sums[r * cols + c] = t;
            if (layers == max_layers && t <= budget) {
                ++qualified;
            }
        }
    }

    return qualified;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_block_frontiers(const int *mat, int rows, int cols, int start_size, int budget, int max_layers, int *layer_sums)
{
    if (!mat || !layer_sums || rows <= 0 || cols <= 0 || start_size <= 0 || max_layers <= 0) return 0;
    if (start_size > budget || max_layers > rows + cols) return 0;
    if (start_size > 9) return 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const ptrdiff_t col_byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    int qualified = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int t = 0;
            int layers = 0;

            for (int size = start_size; t + size <= budget && size < 10; ++size) {
                if (r + size > rows || c + size > cols) break;

                int bottom = r + size - 1;
                int right = c + size - 1;

                const int32_t *row_ptr = (const int32_t *)(mat + bottom * cols + c);
                int remaining = size;
                vint32m1_t vacc = vzero;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    row_ptr += vl;
                    remaining -= (int)vl;
                }
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t row_sum = 0;
                __riscv_vse32_v_i32m1(&row_sum, vred, 1);
                t += (int)row_sum;

                const int32_t *col_ptr = (const int32_t *)(mat + r * cols + right);
                remaining = bottom - r;
                vacc = vzero;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vlse32_v_i32m1(col_ptr, col_byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    col_ptr += (ptrdiff_t)vl * (ptrdiff_t)cols;
                    remaining -= (int)vl;
                }
                vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t col_sum = 0;
                __riscv_vse32_v_i32m1(&col_sum, vred, 1);
                t += (int)col_sum;

                ++layers;
                if (layers >= max_layers) break;
            }

            layer_sums[r * cols + c] = t;
            if (layers == max_layers && t <= budget) {
                ++qualified;
            }
        }
    }

    return qualified;
}
