/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2354
 * Dataset record id: teacher::codenet_55853c422c3ae9a4_variant_b::grounded_direct_v1
 * sample_id: codenet_55853c422c3ae9a4_variant_b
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
int find_value_and_neighborhood_sum(const int *matrix, int rows, int cols, int target, int *sum3x3)
{
    if (matrix == 0 || sum3x3 == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int left = 0;
    int right = rows * cols - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        int row = mid / cols;
        int col = mid - row * cols;
        int value = matrix[row * cols + col];

        if (value == target) {
            int sum = 0;
            int r = row - 1;
            while (r <= row + 1) {
                if (r >= 0 && r < rows) {
                    int c = col - 1;
                    while (c <= col + 1) {
                        if (c >= 0 && c < cols) {
                            sum += matrix[r * cols + c];
                        }
                        ++c;
                    }
                }
                ++r;
            }
            *sum3x3 = sum;
            return mid;
        }

        if (value < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    *sum3x3 = 0;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_value_and_neighborhood_sum(const int *matrix, int rows, int cols, int target, int *sum3x3)
{
    if (matrix == 0 || sum3x3 == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int left = 0;
    int right = rows * cols - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        int value = matrix[mid];

        if (value == target) {
            int row = mid / cols;
            int col = mid - row * cols;

            int c0 = col - 1;
            int c1 = col + 1;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c0 + 1));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int r = row - 1; r <= row + 1; ++r) {
                if ((unsigned)r < (unsigned)rows) {
                    const int32_t *base = (const int32_t *)(matrix + r * cols + c0);
                    vint32m1_t vx = __riscv_vle32_v_i32m1(base, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vx, vl);
                }
            }

            vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vacc0, vl);
            int32_t total = 0;
            size_t vl1 = __riscv_vsetvl_e32m1(1);
            __riscv_vse32_v_i32m1(&total, vred, vl1);
            *sum3x3 = (int)total;
            return mid;
        }

        if (value < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    *sum3x3 = 0;
    return -1;
}
