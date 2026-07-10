/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3741
 * Dataset record id: teacher::codenet_8ffba4cac030afae_variant_b::grounded_direct_v1
 * sample_id: codenet_8ffba4cac030afae_variant_b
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
int find_duplicate_in_matrix_rows(int *matrix, int rows, int cols)
{
    int r, c, k;
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (c = 1; c < cols; ++c) {
            int key = matrix[row_base + c];
            k = c - 1;
            while (k >= 0 && matrix[row_base + k] > key) {
                matrix[row_base + k + 1] = matrix[row_base + k];
                --k;
            }
            matrix[row_base + k + 1] = key;
        }

        for (c = 0; c < cols - 1; ++c) {
            if (matrix[row_base + c] == matrix[row_base + c + 1]) {
                return 1;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_duplicate_in_matrix_rows(int *matrix, int rows, int cols)
{
    int r, c, k;
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int *row_ptr = matrix + row_base;

        for (c = 1; c < cols; ++c) {
            int key = row_ptr[c];
            k = c - 1;
            while (k >= 0 && row_ptr[k] > key) {
                --k;
            }

            {
                int insert_pos = k + 1;
                int remaining = c - insert_pos;
                int end = c - 1;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    int chunk = (int)vl;
                    int start = end - chunk + 1;
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + start), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(row_ptr + start + 1), v, vl);
                    end -= chunk;
                    remaining -= chunk;
                }
                row_ptr[insert_pos] = key;
            }
        }

        if (cols > 1) {
            int pos = 0;
            const int limit = cols - 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);

            vuint32m1_t vflag = __riscv_vmv_v_x_u32m1(0, vlmax);
            const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
            const vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlmax);

            while (pos < limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - pos));
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + pos), vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + pos + 1), vl);
                vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);

                vuint32m1_t vmatch = __riscv_vmerge_vvm_u32m1(vzero, vone, meq, vl);
                vflag = __riscv_vor_vv_u32m1(vflag, vmatch, vl);
                pos += (int)vl;
            }

            vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vflag, vzero, vlmax);
            if (__riscv_vmv_x_s_u32m1_u32(vsum) != 0) {
                return 1;
            }
        }
    }

    return 0;
}
