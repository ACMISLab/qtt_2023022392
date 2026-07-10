/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1461
 * Dataset record id: teacher::codenet_34d19eaaf686bafd_variant_b::grounded_direct_v1
 * sample_id: codenet_34d19eaaf686bafd_variant_b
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
int count_block_sums_equal(const int *matrix, int rows, int cols, int block_h, int block_w, int target) {
    int count = 0;
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    for (int bi = 0; bi <= rows - block_h; ++bi) {
        for (int bj = 0; bj <= cols - block_w; ++bj) {
            int sum = 0;
            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (bi + i) * cols + bj;
                for (int j = 0; j < block_w; ++j) {
                    sum += row_ptr[j];
                }
            }
            if (sum == target) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_sums_equal(const int *matrix, int rows, int cols, int block_h, int block_w, int target)
{
    int count = 0;
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    const int max_bi = rows - block_h;
    const int max_bj = cols - block_w;

    for (int bi = 0; bi <= max_bi; ++bi) {
        const int *restrict row_base = matrix + bi * cols;
        for (int bj = 0; bj <= max_bj; ++bj) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            const int *restrict block_ptr_base = row_base + bj;
            for (int i = 0; i < block_h; ++i) {
                const int *restrict row_ptr = block_ptr_base + i * cols;
                size_t remaining = (size_t)block_w;
                while (remaining) {
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    row_ptr += vl;
                    remaining -= vl;
                }
            }

            size_t vl = __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            int sum = (int)__riscv_vmv_x_s_i32m1_i32(red);
            if (sum == target) {
                ++count;
            }
        }
    }

    return count;
}
