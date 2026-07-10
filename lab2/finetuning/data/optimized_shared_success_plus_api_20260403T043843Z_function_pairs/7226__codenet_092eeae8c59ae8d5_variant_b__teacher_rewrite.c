/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7226
 * Dataset record id: teacher::codenet_092eeae8c59ae8d5_variant_b::grounded_direct_v1
 * sample_id: codenet_092eeae8c59ae8d5_variant_b
 * split: test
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
void local_histogram_median(const int *src, int rows, int cols, int radius, int min_val, int max_val, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0 || max_val < min_val)
    {
        return;
    }

    int range = max_val - min_val + 1;
    if (range <= 0 || range > 4096)
    {
        return;
    }

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            int holes[range];
            for (int k = 0; k < range; ++k)
            {
                holes[k] = 0;
            }

            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int total = 0;
            for (int i = r0; i <= r1; ++i)
            {
                const int *row_ptr = src + i * cols;
                for (int j = c0; j <= c1; ++j)
                {
                    int v = row_ptr[j];
                    if (v < min_val)
                    {
                        v = min_val;
                    }
                    else if (v > max_val)
                    {
                        v = max_val;
                    }

                    holes[v - min_val] += 1;
                    total += 1;
                }
            }

            int target_rank = total / 2;
            int accum = 0;
            int selected = min_val;

            for (int k = 0; k < range; ++k)
            {
                accum += holes[k];
                if (accum > target_rank)
                {
                    selected = k + min_val;
                    break;
                }
            }

            dst[r * cols + c] = selected;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void local_histogram_median(const int *src, int rows, int cols, int radius,
                            int min_val, int max_val, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0 ||
        max_val < min_val) {
        return;
    }

    int range = max_val - min_val + 1;
    if (range <= 0 || range > 4096) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int holes[range];

            // Zero histogram with RVV stores.
            for (int k = 0; k < range;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(range - k));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(holes + k), vzero, vl);
                k += (int)vl;
            }

            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0)
                r0 = 0;
            if (c0 < 0)
                c0 = 0;
            if (r1 >= rows)
                r1 = rows - 1;
            if (c1 >= cols)
                c1 = cols - 1;

            int total = 0;
            for (int i = r0; i <= r1; ++i) {
                const int *row_ptr = src + i * cols;
                for (int j = c0; j <= c1; ++j) {
                    int v = row_ptr[j];
                    if (v < min_val) {
                        v = min_val;
                    } else if (v > max_val) {
                        v = max_val;
                    }
                    holes[v - min_val] += 1;
                    total += 1;
                }
            }

            int target_rank = total / 2;
            int accum = 0;
            int selected = min_val;

            for (int k = 0; k < range; ++k) {
                accum += holes[k];
                if (accum > target_rank) {
                    selected = k + min_val;
                    break;
                }
            }

            dst[r * cols + c] = selected;
        }
    }
}
