/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2505
 * Dataset record id: teacher::codenet_5a9d54ed4db5565a_variant_b::grounded_direct_v1
 * sample_id: codenet_5a9d54ed4db5565a_variant_b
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
int count_target_neighborhoods(const int *matrix, int rows, int cols, int radius, int total) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int span = radius * 2 + 1;
    if (span > rows || span > cols) {
        return 0;
    }

    int ans = 0;
    for (int r = radius; r < rows - radius; ++r) {
        for (int c = radius; c < cols - radius; ++c) {
            int sum = 0;
            for (int dr = -radius; dr <= radius; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    sum += row_ptr[c + dc];
                }
            }
            if (sum == total) {
                ans++;
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_neighborhoods(const int *matrix, int rows, int cols, int radius, int total)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int span = radius * 2 + 1;
    if (span > rows || span > cols) {
        return 0;
    }

    int ans = 0;

    for (int r = radius; r < rows - radius; ++r) {
        for (int c = radius; c < cols - radius; ++c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)span);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            int sum_tail = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                const int *ptr = matrix + (r + dr) * cols + (c - radius);
                int remaining = span;
                while (remaining >= (int)vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    ptr += (int)vl;
                    remaining -= (int)vl;
                }
                while (remaining > 0) {
                    sum_tail += *ptr++;
                    --remaining;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            int sum = __riscv_vmv_x_s_i32m1_i32(red) + sum_tail;
            if (sum == total) {
                ++ans;
            }
        }
    }

    return ans;
}
