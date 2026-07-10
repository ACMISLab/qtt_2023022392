/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6747
 * Dataset record id: teacher::codenet_3b059c961f8211bf_variant_b::grounded_direct_v1
 * sample_id: codenet_3b059c961f8211bf_variant_b
 * split: val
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
int search_matrix_and_accumulate_window(const int *matrix, int rows, int cols, int target, int radius, int *window_sum)
{
    if (!matrix || !window_sum || rows <= 0 || cols <= 0 || radius < 0)
        return 0;

    int r = 0;
    int c = cols - 1;

    while (r < rows && c >= 0) {
        int current = matrix[r * cols + c];
        int d = target - current;

        if (d == 0) {
            int sum = 0;
            int rr = r - radius;
            int rr_end = r + radius;

            while (rr <= rr_end) {
                if (rr >= 0 && rr < rows) {
                    const int *row_ptr = matrix + rr * cols;
                    int cc = c - radius;
                    int cc_end = c + radius;

                    while (cc <= cc_end) {
                        if (cc >= 0 && cc < cols)
                            sum += row_ptr[cc];
                        ++cc;
                    }
                }
                ++rr;
            }

            *window_sum = sum;
            return 1;
        } else if (d < 0) {
            --c;
        } else {
            ++r;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search_matrix_and_accumulate_window(const int *matrix, int rows, int cols, int target, int radius, int *window_sum)
{
    if (!matrix || !window_sum || rows <= 0 || cols <= 0 || radius < 0)
        return 0;

    int r = 0;
    int c = cols - 1;

    while (r < rows && c >= 0) {
        int current = matrix[r * cols + c];
        int d = target - current;

        if (d == 0) {
            int sum = 0;

            int rr = r - radius;
            int rr_end = r + radius;
            while (rr <= rr_end) {
                if (rr >= 0 && rr < rows) {
                    const int *row_ptr = matrix + rr * cols;

                    int cc0 = c - radius;
                    int cc1 = c + radius;
                    if (cc0 < 0) cc0 = 0;
                    if (cc1 >= cols) cc1 = cols - 1;

                    int n = cc1 - cc0 + 1;
                    if (n > 0) {
                        int idx = cc0;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                        int remaining = n;
                        while (remaining >= (int)vl) {
                            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + idx), vl);
                            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                            idx += (int)vl;
                            remaining -= (int)vl;
                        }

                        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vl);
                        int32_t lane0 = 0;
                        __riscv_vse32_v_i32m1(&lane0, red, 1);
                        sum += (int)lane0;

                        for (int t = 0; t < remaining; ++t) {
                            sum += row_ptr[idx + t];
                        }
                    }
                }
                ++rr;
            }

            *window_sum = sum;
            return 1;
        } else if (d < 0) {
            --c;
        } else {
            ++r;
        }
    }

    return 0;
}
