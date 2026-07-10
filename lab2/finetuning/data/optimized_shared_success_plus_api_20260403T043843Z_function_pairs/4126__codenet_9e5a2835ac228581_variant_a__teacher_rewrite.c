/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4126
 * Dataset record id: teacher::codenet_9e5a2835ac228581_variant_a::grounded_direct_v1
 * sample_id: codenet_9e5a2835ac228581_variant_a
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
int max_strided_path_score(const int *grid, int rows, int cols, int stride, int blocked_value, int *dp)
{
    if (!grid || !dp || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    const int neg_inf = -1073741824;
    for (int j = 0; j < cols; ++j) {
        dp[j] = neg_inf;
    }

    for (int i = 0; i < rows; ++i) {
        int row_base = i * stride;
        for (int j = 0; j < cols; ++j) {
            int cell = grid[row_base + j];
            if (cell == blocked_value) {
                dp[j] = neg_inf;
                continue;
            }

            if (i == 0 && j == 0) {
                dp[j] = cell;
                continue;
            }

            int from_up = dp[j];
            int from_left = (j > 0) ? dp[j - 1] : neg_inf;
            int best_prev = (from_up > from_left) ? from_up : from_left;

            if (best_prev == neg_inf) {
                dp[j] = neg_inf;
            } else {
                int score = best_prev + cell;
                if ((j & 1) && cell > 0) {
                    score -= 1;
                }
                dp[j] = score;
            }
        }
    }

    return (dp[cols - 1] == neg_inf) ? 0 : dp[cols - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_strided_path_score(const int *grid, int rows, int cols, int stride, int blocked_value, int *dp)
{
    if (!grid || !dp || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    const int neg_inf = -1073741824;

    // Initialize dp to neg_inf
    for (int j = 0; j < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        __riscv_vse32_v_i32m1(dp + j, __riscv_vmv_v_x_i32m1(neg_inf, vl), vl);
        j += (int)vl;
    }

    for (int i = 0; i < rows; ++i) {
        const int *row = grid + (ptrdiff_t)i * (ptrdiff_t)stride;

        // Column 0 is independent of the left neighbor; handle scalar (also covers the base case).
        {
            int cell0 = row[0];
            int out0;
            if (cell0 == blocked_value) {
                out0 = neg_inf;
            } else if (i == 0) {
                out0 = cell0;
            } else {
                int from_up0 = dp[0];
                out0 = (from_up0 == neg_inf) ? neg_inf : (from_up0 + cell0);
            }
            dp[0] = out0;
        }

        int left = dp[0];
        for (int j = 1; j < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));

            vint32m1_t vcell = __riscv_vle32_v_i32m1(row + j, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(dp + j, vl);

            // Penalty: if (col is odd) && (cell > 0) then cell_adj = cell - 1
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vuint32m1_t vodd = __riscv_vand_vx_u32m1(vcol, 1u, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vodd, 0u, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vcell, 0, vl);
            vbool32_t m_pen = __riscv_vmand_mm_b32(m_odd, m_pos, vl);
            vint32m1_t vcell_adj = __riscv_vsub_vx_i32m1_m(m_pen, vcell, 1, vl);

            vbool32_t m_block = __riscv_vmseq_vx_i32m1_b32(vcell, blocked_value, vl);
            vbool32_t m_not_block = __riscv_vmnot_m_b32(m_block, vl);

            // Transform per cell: out = max(left + a, b), with saturation for neg_inf
            // a = cell_adj (or neg_inf if blocked)
            // b = up + cell_adj (or neg_inf if up is neg_inf or blocked)
            vint32m1_t va = __riscv_vmv_v_x_i32m1(neg_inf, vl);
            va = __riscv_vadd_vx_i32m1_mu(m_not_block, va, vcell_adj, 0, vl);

            vbool32_t m_up_valid = __riscv_vmsne_vx_i32m1_b32(vup, neg_inf, vl);
            vbool32_t m_b_valid = __riscv_vmand_mm_b32(m_not_block, m_up_valid, vl);
            vint32m1_t vb = __riscv_vmv_v_x_i32m1(neg_inf, vl);
            vb = __riscv_vadd_vv_i32m1_mu(m_b_valid, vb, vup, vcell_adj, vl);

            // Inclusive prefix-scan of (a, b) with operator:
            // (A1,B1) ⊗ (A2,B2) = (A1 + A2, max(B1 + A2, B2)),
            // using neg_inf as -inf with saturating add.
            vint32m1_t vA = va;
            vint32m1_t vB = vb;

            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t vA_fill = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vB_fill = __riscv_vmv_v_x_i32m1(neg_inf, vl);
                vint32m1_t vA_sh = __riscv_vslideup_vx_i32m1(vA_fill, vA, off, vl);
                vint32m1_t vB_sh = __riscv_vslideup_vx_i32m1(vB_fill, vB, off, vl);

                vbool32_t mA1 = __riscv_vmsne_vx_i32m1_b32(vA_sh, neg_inf, vl);
                vbool32_t mA2 = __riscv_vmsne_vx_i32m1_b32(vA, neg_inf, vl);
                vbool32_t mA_ok = __riscv_vmand_mm_b32(mA1, mA2, vl);

                vint32m1_t vA_new = __riscv_vmv_v_x_i32m1(neg_inf, vl);
                vA_new = __riscv_vadd_vv_i32m1_mu(mA_ok, vA_new, vA_sh, vA, vl);

                vbool32_t mB1 = __riscv_vmsne_vx_i32m1_b32(vB_sh, neg_inf, vl);
                vbool32_t mBA_ok = __riscv_vmand_mm_b32(mB1, mA2, vl);
                vint32m1_t vB_sh_plus = __riscv_vmv_v_x_i32m1(neg_inf, vl);
                vB_sh_plus = __riscv_vadd_vv_i32m1_mu(mBA_ok, vB_sh_plus, vB_sh, vA, vl);

                vint32m1_t vB_new = __riscv_vmax_vv_i32m1(vB_sh_plus, vB, vl);

                vA = vA_new;
                vB = vB_new;
            }

            // Apply carry-in from the left and write results.
            vint32m1_t vout;
            if (left == neg_inf) {
                vout = vB;
            } else {
                vint32m1_t vleft = __riscv_vmv_v_x_i32m1(left, vl);
                vbool32_t mA_valid2 = __riscv_vmsne_vx_i32m1_b32(vA, neg_inf, vl);
                vint32m1_t vleft_plus = __riscv_vmv_v_x_i32m1(neg_inf, vl);
                vleft_plus = __riscv_vadd_vv_i32m1_mu(mA_valid2, vleft_plus, vleft, vA, vl);
                vout = __riscv_vmax_vv_i32m1(vleft_plus, vB, vl);
            }

            __riscv_vse32_v_i32m1(dp + j, vout, vl);
            left = dp[j + (int)vl - 1];
            j += (int)vl;
        }
    }

    return (dp[cols - 1] == neg_inf) ? 0 : dp[cols - 1];
}
