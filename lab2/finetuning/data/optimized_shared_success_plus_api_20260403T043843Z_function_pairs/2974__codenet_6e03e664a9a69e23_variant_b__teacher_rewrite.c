/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2974
 * Dataset record id: teacher::codenet_6e03e664a9a69e23_variant_b::grounded_direct_v1
 * sample_id: codenet_6e03e664a9a69e23_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void budgeted_block_blur(const float *in, float *out, int rows, int cols, int budget) {
    if (!in || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int idx = 0; idx < rows * cols; ++idx) {
        out[idx] = 0.0f;
    }

    int rem = budget;
    int a_begin = (rem > 27) ? (rem - 27) : 0;
    int a_end = (rem < 9) ? rem : 9;

    for (int a = a_begin; a <= a_end; ++a) {
        rem -= a;

        int b_begin = (rem > 18) ? (rem - 18) : 0;
        int b_end = (rem < 9) ? rem : 9;

        for (int b = b_begin; b <= b_end; ++b) {
            rem -= b;

            int c_begin = (rem > 9) ? (rem - 9) : 0;
            int c_end = (rem < 9) ? rem : 9;

            for (int c = c_begin; c <= c_end; ++c) {
                int center_r = (rows == 1) ? 0 : (a * (rows - 1) + 4) / 9;
                int center_c = (cols == 1) ? 0 : (b * (cols - 1) + 4) / 9;
                int radius = (c % 3) + 1;

                int r0 = center_r - radius;
                int r1 = center_r + radius;
                int c0 = center_c - radius;
                int c1 = center_c + radius;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                float sum = 0.0f;
                int count = 0;

                for (int r = r0; r <= r1; ++r) {
                    const float *row_ptr = in + r * cols;
                    for (int col = c0; col <= c1; ++col) {
                        sum += row_ptr[col];
                        ++count;
                    }
                }

                if (count > 0) {
                    out[center_r * cols + center_c] += sum / (float)count;
                }
            }

            rem += b;
        }

        rem += a;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void budgeted_block_blur(const float *in, float *out, int rows, int cols, int budget)
{
    if (!in || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vfloat32m1_t vzero_chunk = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(out + idx, vzero_chunk, vl);
        idx += (int)vl;
    }

    int rem = budget;
    int a_begin = (rem > 27) ? (rem - 27) : 0;
    int a_end = (rem < 9) ? rem : 9;

    for (int a = a_begin; a <= a_end; ++a) {
        rem -= a;

        int b_begin = (rem > 18) ? (rem - 18) : 0;
        int b_end = (rem < 9) ? rem : 9;

        for (int b = b_begin; b <= b_end; ++b) {
            rem -= b;

            int c_begin = (rem > 9) ? (rem - 9) : 0;
            int c_end = (rem < 9) ? rem : 9;

            for (int c = c_begin; c <= c_end; ++c) {
                int center_r = (rows == 1) ? 0 : (a * (rows - 1) + 4) / 9;
                int center_c = (cols == 1) ? 0 : (b * (cols - 1) + 4) / 9;
                int radius = (c % 3) + 1;

                int r0 = center_r - radius;
                int r1 = center_r + radius;
                int c0 = center_c - radius;
                int c1 = center_c + radius;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                float sum = 0.0f;
                int count = 0;

                for (int r = r0; r <= r1; ++r) {
                    const float *row_ptr = in + r * cols;
                    for (int col = c0; col <= c1; ++col) {
                        sum += row_ptr[col];
                        ++count;
                    }
                }

                if (count > 0) {
                    out[center_r * cols + center_c] += sum / (float)count;
                }
            }

            rem += b;
        }

        rem += a;
    }
}
