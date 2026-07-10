/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4883
 * Dataset record id: teacher::codenet_bf3548a041163919_variant_b::grounded_direct_v1
 * sample_id: codenet_bf3548a041163919_variant_b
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
int accumulate_zigzag_neighborhoods(const float *matrix, int rows, int cols, int start_col, int rr, float *out)
{
    int row;
    int base_col;
    int o;

    if (!matrix || !out || rows < 3 || cols < 3) {
        return 0;
    }

    if (start_col < 1) {
        start_col = 1;
    } else if (start_col > cols - 2) {
        start_col = cols - 2;
    }

    if (rr < 2) {
        rr = 2;
    }

    row = 1;
    base_col = start_col;
    o = 0;

    while (row < rows - 1) {
        int col = base_col;
        int delta = 2 * base_col;

        if (delta < 1) {
            delta = 1;
        }

        while (col < cols - 1) {
            float sum = 0.0f;
            int dr = -1;

            while (dr <= 1) {
                int dc = -1;
                int base = (row + dr) * cols + col;

                while (dc <= 1) {
                    sum += matrix[base + dc];
                    dc++;
                }
                dr++;
            }

            out[o++] = sum;

            delta = rr - delta;
            if (delta < 1) {
                delta = 1;
            }
            col += delta;
        }

        base_col++;
        if (base_col >= cols - 1) {
            base_col = 1;
        }
        row++;
    }

    return o;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_zigzag_neighborhoods(const float *matrix, int rows, int cols, int start_col, int rr, float *out)
{
    int row;
    int base_col;
    int o;

    if (!matrix || !out || rows < 3 || cols < 3) {
        return 0;
    }

    if (start_col < 1) {
        start_col = 1;
    } else if (start_col > cols - 2) {
        start_col = cols - 2;
    }

    if (rr < 2) {
        rr = 2;
    }

    row = 1;
    base_col = start_col;
    o = 0;

    {
        const size_t vl3 = __riscv_vsetvl_e32m1(3);

        while (row < rows - 1) {
            int col = base_col;
            int delta = 2 * base_col;

            if (delta < 1) {
                delta = 1;
            }

            while (col < cols - 1) {
                float sum = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) {
                    const float *base_ptr = matrix + (row + dr) * cols + (col - 1);
                    vfloat32m1_t vrow = __riscv_vle32_v_f32m1(base_ptr, vl3);
                    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(sum, 1);
                    vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vrow, vinit, vl3);
                    sum = __riscv_vfmv_f_s_f32m1_f32(vred);
                }
                out[o++] = sum;

                delta = rr - delta;
                if (delta < 1) {
                    delta = 1;
                }
                col += delta;
            }

            base_col++;
            if (base_col >= cols - 1) {
                base_col = 1;
            }
            row++;
        }
    }

    return o;
}
