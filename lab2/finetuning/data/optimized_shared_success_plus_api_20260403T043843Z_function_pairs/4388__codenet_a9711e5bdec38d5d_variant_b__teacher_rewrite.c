/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4388
 * Dataset record id: teacher::codenet_a9711e5bdec38d5d_variant_b::grounded_direct_v1
 * sample_id: codenet_a9711e5bdec38d5d_variant_b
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
int compact_rows_and_neighborhood_sum(const int *src, int rows, int cols, int *compacted, int *neigh_sum)
{
    int total_nonzero = 0;
    int r, c;

    for (r = 0; r < rows; ++r) {
        const int *in_row = src + r * cols;
        int *out_row = compacted + r * cols;
        int write = 0;

        for (c = 0; c < cols; ++c) {
            int v = in_row[c];
            if (v != 0) {
                out_row[write] = v;
                ++write;
                ++total_nonzero;
            }
        }

        for (; write < cols; ++write) {
            out_row[write] = 0;
        }
    }

    for (r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int rr, cc;
            int sum = 0;

            for (rr = r0; rr <= r1; ++rr) {
                const int *nbr_row = compacted + rr * cols;
                for (cc = c0; cc <= c1; ++cc) {
                    sum += nbr_row[cc];
                }
            }

            neigh_sum[r * cols + c] = sum;
        }
    }

    return total_nonzero;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_rows_and_neighborhood_sum(const int *src, int rows, int cols, int *compacted, int *neigh_sum)
{
    int total_nonzero = 0;
    int r, c;

    for (r = 0; r < rows; ++r) {
        const int *in_row = src + r * cols;
        int *out_row = compacted + r * cols;
        int write = 0;

        for (c = 0; c < cols; ++c) {
            int v = in_row[c];
            if (v != 0) {
                out_row[write] = v;
                ++write;
                ++total_nonzero;
            }
        }

        while (write < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - write));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + write), vzero, vl);
            write += (int)vl;
        }
    }

    for (r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int out_base = r * cols;

        if (cols <= 0) {
            continue;
        }

        {
            int c_left = 0;
            int c_right = (cols > 1) ? 1 : 0;
            int sum = 0;
            int rr, cc;
            for (rr = r0; rr <= r1; ++rr) {
                const int *nbr_row = compacted + rr * cols;
                for (cc = c_left; cc <= c_right; ++cc) {
                    sum += nbr_row[cc];
                }
            }
            neigh_sum[out_base] = sum;
        }

        if (cols > 2) {
            int limit = cols - 1;
            int ci = 1;
            while (ci < limit) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(limit - ci));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                int rr;

                for (rr = r0; rr <= r1; ++rr) {
                    const int *rowp = compacted + rr * cols;
                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(rowp + ci - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(rowp + ci), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(rowp + ci + 1), vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(vlft, vmid, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, vrgt, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(neigh_sum + out_base + ci), vsum, vl);
                ci += (int)vl;
            }
        }

        if (cols > 1) {
            int c_left = cols - 2;
            int c_right = cols - 1;
            int sum = 0;
            int rr, cc;
            for (rr = r0; rr <= r1; ++rr) {
                const int *nbr_row = compacted + rr * cols;
                for (cc = c_left; cc <= c_right; ++cc) {
                    sum += nbr_row[cc];
                }
            }
            neigh_sum[out_base + cols - 1] = sum;
        }
    }

    return total_nonzero;
}
