/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1116
 * Dataset record id: teacher::codenet_277f8aef508e0e3a_variant_b::grounded_direct_v1
 * sample_id: codenet_277f8aef508e0e3a_variant_b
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
int count_normalized_tile_sums(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int target_sum) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;
    if (block_h > rows || block_w > cols) return 0;

    int count = 0;
    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int sum = 0;
            for (int br = 0; br < block_h; br += 2) {
                for (int bc = 0; bc < block_w; bc += 2) {
                    int r = r0 + br;
                    int c = c0 + bc;
                    sum += matrix[r][c];
                    if (bc + 1 < block_w) sum += matrix[r][c + 1];
                    if (br + 1 < block_h) sum += matrix[r + 1][c];
                    if (br + 1 < block_h && bc + 1 < block_w) sum += matrix[r + 1][c + 1];
                }
            }
            if (sum == target_sum) count++;
        }
    }

    long long denom = 1;
    for (int i = 2; i <= block_h; ++i) {
        if (denom > 2147483647LL / i) {
            denom = 2147483647LL;
            break;
        }
        denom *= i;
    }
    for (int i = 2; i <= block_w; ++i) {
        if (denom > 2147483647LL / i) {
            denom = 2147483647LL;
            break;
        }
        denom *= i;
    }

    if (denom <= 1) return count;
    return count / (int)denom;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_normalized_tile_sums(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int target_sum)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;
    if (block_h > rows || block_w > cols) return 0;

    size_t bw = (size_t)block_w;
    size_t vl = __riscv_vsetvl_e32m1(bw);
    size_t limit = bw - (bw % vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int count = 0;
    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int sum = 0;
            for (int br = 0; br < block_h; ++br) {
                const int32_t *row_ptr = (const int32_t *)&matrix[r0 + br][c0];

                vint32m1_t vacc = vzero;
                size_t bc = 0;
                for (; bc < limit; bc += vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + bc, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t lane0 = 0;
                __riscv_vse32_v_i32m1(&lane0, red, 1);

                int tail_sum = 0;
                for (; bc < bw; ++bc) tail_sum += row_ptr[bc];
                sum += (int)lane0 + tail_sum;
            }
            if (sum == target_sum) {
                ++count;
            }
        }
    }

    long long denom = 1;
    for (int i = 2; i <= block_h; ++i) {
        if (denom > 2147483647LL / i) {
            denom = 2147483647LL;
            break;
        }
        denom *= i;
    }
    for (int i = 2; i <= block_w; ++i) {
        if (denom > 2147483647LL / i) {
            denom = 2147483647LL;
            break;
        }
        denom *= i;
    }

    if (denom <= 1) return count;
    return count / (int)denom;
}
