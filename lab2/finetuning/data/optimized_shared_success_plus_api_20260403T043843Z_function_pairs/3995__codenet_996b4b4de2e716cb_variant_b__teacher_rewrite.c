/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3995
 * Dataset record id: teacher::codenet_996b4b4de2e716cb_variant_b::grounded_direct_v1
 * sample_id: codenet_996b4b4de2e716cb_variant_b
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
int compact_matrix_pairs_on_zero(int rows, int cols, int matrix[rows][cols], int removed_left[rows][cols], int remaining_len[rows]) {
    int total_removed = 0;

    for (int r = 0; r < rows; ++r) {
        int read = 0;
        int write = 0;
        int removed = 0;

        while (read < cols) {
            if (read + 1 < cols && matrix[r][read + 1] == 0) {
                removed_left[r][removed] = matrix[r][read];
                removed++;
                total_removed++;
                read += 2;
            } else {
                matrix[r][write] = matrix[r][read];
                write++;
                read++;
            }
        }

        remaining_len[r] = write;

        while (write < cols) {
            matrix[r][write] = 0;
            write++;
        }

        while (removed < cols) {
            removed_left[r][removed] = 0;
            removed++;
        }
    }

    return total_removed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_matrix_pairs_on_zero(int rows, int cols, int matrix[rows][cols], int removed_left[rows][cols], int remaining_len[rows])
{
    int total_removed = 0;

    for (int r = 0; r < rows; ++r) {
        int32_t *m_row = (int32_t *)&matrix[r][0];
        int32_t *rem_row = (int32_t *)&removed_left[r][0];

        int read = 0;
        int write = 0;
        int removed = 0;

        int prev = 0;
        int have_prev = 0;

        while (read < cols) {
            if (!have_prev) {
                prev = m_row[read];
                have_prev = 1;
                read++;
                continue;
            }

            size_t remaining = (size_t)(cols - read);
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(m_row + read), vl);
            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vcur, 0, vl);
            long first = __riscv_vfirst_m_b32(mzero, vl);

            if (first < 0) {
                vint32m1_t vout = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);
                __riscv_vse32_v_i32m1(m_row + write, vout, vl);

                vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vcur, vl - 1, vl);
                prev = __riscv_vmv_x_s_i32m1_i32(vlast);

                write += (int)vl;
                read += (int)vl;
                continue;
            }

            if (first > 0) {
                size_t vlp = (size_t)first;
                vint32m1_t vout = __riscv_vslide1up_vx_i32m1(vcur, prev, vlp);
                __riscv_vse32_v_i32m1(m_row + write, vout, vlp);

                vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vcur, vlp - 1, vlp);
                prev = __riscv_vmv_x_s_i32m1_i32(vlast);

                write += (int)vlp;
                read += (int)vlp;
            }

            rem_row[removed] = prev;
            removed++;
            total_removed++;
            have_prev = 0;
            read++;
        }

        if (have_prev) {
            m_row[write] = prev;
            write++;
        }

        remaining_len[r] = write;

        for (int pos = write; pos < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - pos));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(m_row + pos, vz, vl);
            pos += (int)vl;
        }

        for (int pos = removed; pos < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - pos));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(rem_row + pos, vz, vl);
            pos += (int)vl;
        }
    }

    return total_removed;
}
