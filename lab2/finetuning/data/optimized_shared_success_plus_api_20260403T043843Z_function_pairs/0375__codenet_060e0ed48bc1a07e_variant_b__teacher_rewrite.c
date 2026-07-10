/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0375
 * Dataset record id: teacher::codenet_060e0ed48bc1a07e_variant_b::grounded_direct_v1
 * sample_id: codenet_060e0ed48bc1a07e_variant_b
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
int compact_rows_by_neighbor_sum(const int *matrix, int rows, int cols, int min_score, int *packed, int *scores) {
    int r, c, kept = 0;

    if (!matrix || !packed || !scores || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int score = 0;

        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = matrix[idx];

            if (v != 0) {
                int local = v;
                if (r > 0) local += matrix[idx - cols];
                if (r + 1 < rows) local += matrix[idx + cols];
                if (c > 0) local += matrix[idx - 1];
                if (c + 1 < cols) local += matrix[idx + 1];
                score += local;
            }
        }

        if (score >= min_score) {
            int src_base = r * cols;
            int dst_base = kept * cols;

            scores[kept] = score;

            for (c = 0; c + 3 < cols; c += 4) {
                packed[dst_base + c] = matrix[src_base + c];
                packed[dst_base + c + 1] = matrix[src_base + c + 1];
                packed[dst_base + c + 2] = matrix[src_base + c + 2];
                packed[dst_base + c + 3] = matrix[src_base + c + 3];
            }
            for (; c < cols; ++c) {
                packed[dst_base + c] = matrix[src_base + c];
            }

            ++kept;
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_rows_by_neighbor_sum(const int *matrix, int rows, int cols, int min_score, int *packed, int *scores)
{
    int r, c, kept = 0;

    if (!matrix || !packed || !scores || rows <= 0 || cols <= 0) {
        return 0;
    }

    size_t vlmax32 = __riscv_vsetvlmax_e32m1();

    for (r = 0; r < rows; ++r) {
        int score = 0;
        int row_base = r * cols;
        const int *row_ptr = matrix + row_base;
        const int *up_ptr = (r > 0) ? (row_ptr - cols) : 0;
        const int *down_ptr = (r + 1 < rows) ? (row_ptr + cols) : 0;

        if (cols == 1) {
            int v = row_ptr[0];
            if (v != 0) {
                int local = v;
                if (up_ptr) local += up_ptr[0];
                if (down_ptr) local += down_ptr[0];
                score += local;
            }
        } else {
            {
                int v = row_ptr[0];
                if (v != 0) {
                    int local = v;
                    if (up_ptr) local += up_ptr[0];
                    if (down_ptr) local += down_ptr[0];
                    local += row_ptr[1];
                    score += local;
                }
            }

            if (cols > 2) {
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax32);
                int vec_end = cols - 1;
                c = 1;
                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vint32m1_t vlocal = vcenter;

                    if (up_ptr) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + c, vl);
                        vlocal = __riscv_vadd_vv_i32m1(vlocal, vup, vl);
                    }
                    if (down_ptr) {
                        vint32m1_t vdn = __riscv_vle32_v_i32m1(down_ptr + c, vl);
                        vlocal = __riscv_vadd_vv_i32m1(vlocal, vdn, vl);
                    }

                    vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                    vlocal = __riscv_vadd_vv_i32m1(vlocal, vleft, vl);
                    vlocal = __riscv_vadd_vv_i32m1(vlocal, vright, vl);

                    vbool32_t mnonzero = __riscv_vmsne_vx_i32m1_b32(vcenter, 0, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vmasked = __riscv_vmerge_vvm_i32m1(vzero, vlocal, mnonzero, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vmasked, vl);

                    c += (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax32);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax32);
                int32_t partial;
                __riscv_vse32_v_i32m1(&partial, vred, 1);
                score += (int)partial;
            }

            {
                int v = row_ptr[cols - 1];
                if (v != 0) {
                    int local = v;
                    if (up_ptr) local += up_ptr[cols - 1];
                    if (down_ptr) local += down_ptr[cols - 1];
                    local += row_ptr[cols - 2];
                    score += local;
                }
            }
        }

        if (score >= min_score) {
            int src_base = row_base;
            int dst_base = kept * cols;
            int copied = 0;

            scores[kept] = score;

            while (copied < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - copied));
                vint32m1_t v = __riscv_vle32_v_i32m1(matrix + src_base + copied, vl);
                __riscv_vse32_v_i32m1(packed + dst_base + copied, v, vl);
                copied += (int)vl;
            }

            ++kept;
        }
    }

    return kept;
}
