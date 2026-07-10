/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0390
 * Dataset record id: teacher::codenet_072e61e70330e3d0_variant_b::grounded_direct_v1
 * sample_id: codenet_072e61e70330e3d0_variant_b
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
int count_high_energy_blocks(const int *matrix, int rows, int cols,
                             int block_rows, int block_cols, int threshold)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 ||
        block_rows <= 0 || block_cols <= 0 ||
        block_rows > rows || block_cols > cols) {
        return 0;
    }

    int total = 0;
    for (int r = 0; r <= rows - block_rows; ++r) {
        for (int c = 0; c <= cols - block_cols; ++c) {
            int sum = 0;
            for (int br = 0; br < block_rows; ++br) {
                const int *p = matrix + (r + br) * cols + c;
                for (int bc = 0; bc < block_cols; ++bc) {
                    sum += p[bc];
                }
            }
            if (sum >= threshold) {
                total++;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_high_energy_blocks(const int *matrix, int rows, int cols, int block_rows, int block_cols, int threshold)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 ||
        block_rows <= 0 || block_cols <= 0 ||
        block_rows > rows || block_cols > cols) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)block_cols);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int r_end = rows - block_rows;
    int c_end = cols - block_cols;

    int total = 0;
    for (int r = 0; r <= r_end; ++r) {
        const int *row0 = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
        for (int c = 0; c <= c_end; ++c) {
            int sum = 0;
            const int *p = row0 + c;
            for (int br = 0; br < block_rows; ++br) {
                if (block_cols >= 2) {
                    vint32m1_t vacc = vzero;
                    size_t bc = 0;
                    for (; bc + vl <= (size_t)block_cols; bc += vl) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(p + bc, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    }
                    vacc = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                    int partial = __riscv_vmv_x_s_i32m1_i32(vacc);

                    for (; bc < (size_t)block_cols; ++bc) {
                        partial += p[bc];
                    }
                    sum += partial;
                } else {
                    sum += p[0];
                }
                p += cols;
            }
            if (sum >= threshold) {
                total++;
            }
        }
    }

    return total;
}
