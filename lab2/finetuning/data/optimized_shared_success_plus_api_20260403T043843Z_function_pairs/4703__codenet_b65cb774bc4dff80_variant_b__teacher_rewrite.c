/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4703
 * Dataset record id: teacher::codenet_b65cb774bc4dff80_variant_b::grounded_direct_v1
 * sample_id: codenet_b65cb774bc4dff80_variant_b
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
int compute_diagonal_capped_block_sums(const int *matrix, int rows, int cols, int ld,
                                       int budget, int *out, int out_ld)
{
    int nonempty = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            int cnt = 0;
            for (int br = 0; br < 8 && r + br < rows; ++br) {
                int row_slack = budget - (r + br);
                if (row_slack < 0)
                    break;
                if (row_slack > cols)
                    continue;
                for (int bc = 0; bc < 8 && c + bc < cols; ++bc) {
                    int diag = r + br + c + bc;
                    if (diag > budget)
                        continue;
                    if (budget - diag > 6)
                        continue;
                    acc += matrix[(r + br) * ld + (c + bc)];
                    cnt++;
                }
            }
            out[r * out_ld + c] = (cnt > 0) ? (acc / cnt) : 0;
            if (cnt > 0)
                nonempty++;
        }
    }
    return nonempty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_diagonal_capped_block_sums(const int *matrix, int rows, int cols, int ld, int budget, int *out, int out_ld)
{
    int nonempty = 0;
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            int cnt = 0;

            for (int br = 0; br < 8 && (r + br) < rows; ++br) {
                int rr = r + br;
                int row_slack = budget - rr;
                if (row_slack < 0) {
                    break;
                }
                if (row_slack > cols) {
                    continue;
                }

                int bc_limit = cols - c;
                if (bc_limit > 8) {
                    bc_limit = 8;
                }
                if (bc_limit <= 0) {
                    continue;
                }

                int base_diag = rr + c;
                int bc_low = (budget - 6) - base_diag;
                int bc_high = budget - base_diag;

                if (bc_low < 0) {
                    bc_low = 0;
                }
                if (bc_high >= bc_limit) {
                    bc_high = bc_limit - 1;
                }

                if (bc_low > bc_high) {
                    continue;
                }

                int span = bc_high - bc_low + 1;
                const int *src = matrix + rr * ld + c + bc_low;
                size_t vl = __riscv_vsetvl_e32m2((size_t)span);
                vint32m2_t v = __riscv_vle32_v_i32m2((const int32_t *)src, vl);
                vint32m1_t vsum = __riscv_vredsum_vs_i32m2_i32m1(v, vzero, vl);
                acc += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
                cnt += span;
            }

            out[r * out_ld + c] = (cnt > 0) ? (acc / cnt) : 0;
            if (cnt > 0) {
                nonempty++;
            }
        }
    }
    return nonempty;
}
