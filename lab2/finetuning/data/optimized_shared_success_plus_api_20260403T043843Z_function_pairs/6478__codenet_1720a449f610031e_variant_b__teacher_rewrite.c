/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6478
 * Dataset record id: teacher::codenet_1720a449f610031e_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1720a449f610031e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int locate_value_and_sum_neighborhood(const int *matrix, int rows, int cols, int target, int radius) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        const int *row_ptr = matrix + r * cols;
        int low = 0;
        int high = cols - 1;

        while (low <= high && target >= row_ptr[low] && target <= row_ptr[high]) {
            int low_val = row_ptr[low];
            int high_val = row_ptr[high];
            int mid;

            if (high_val == low_val) {
                mid = low + ((high - low) >> 1);
            } else {
                long long numer = (long long)(target - low_val) * (high - low);
                mid = low + (int)(numer / (high_val - low_val));
            }

            if (mid < low) {
                mid = low;
            } else if (mid > high) {
                mid = high;
            }

            if (row_ptr[mid] == target) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = mid - radius;
                int c1 = mid + radius;
                int sum = 0;

                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }
                if (c0 < 0) {
                    c0 = 0;
                }
                if (c1 >= cols) {
                    c1 = cols - 1;
                }

                int rr = r0;
                while (rr <= r1) {
                    const int *scan_row = matrix + rr * cols;
                    int cc = c0;
                    while (cc <= c1) {
                        sum += scan_row[cc];
                        cc++;
                    }
                    rr++;
                }
                return sum;
            }

            if (row_ptr[mid] < target) {
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }

        r++;
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_value_and_sum_neighborhood(const int *matrix, int rows, int cols, int target, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        const int *row_ptr = matrix + r * cols;
        int low = 0;
        int high = cols - 1;

        while (low <= high && target >= row_ptr[low] && target <= row_ptr[high]) {
            int low_val = row_ptr[low];
            int high_val = row_ptr[high];
            int mid;

            if (high_val == low_val) {
                mid = low + ((high - low) >> 1);
            } else {
                long long numer = (long long)(target - low_val) * (high - low);
                mid = low + (int)(numer / (high_val - low_val));
            }

            if (mid < low) {
                mid = low;
            } else if (mid > high) {
                mid = high;
            }

            if (row_ptr[mid] == target) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = mid - radius;
                int c1 = mid + radius;
                int width;
                size_t vlmax;
                vint32m1_t vacc;

                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }
                if (c0 < 0) {
                    c0 = 0;
                }
                if (c1 >= cols) {
                    c1 = cols - 1;
                }

                width = c1 - c0 + 1;
                vlmax = __riscv_vsetvl_e32m1((size_t)width);
                vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (int rr = r0; rr <= r1; ++rr) {
                    const int *scan_row = matrix + rr * cols;
                    int cc = c0;
                    while (cc <= c1) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - cc + 1));
                        vint32m1_t vec = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(scan_row + cc), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vec, vl);
                        cc += (int)vl;
                    }
                }

                {
                    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    const int sum =
                        __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
                    return sum;
                }
            }

            if (row_ptr[mid] < target) {
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }

        r++;
    }

    return -1;
}
