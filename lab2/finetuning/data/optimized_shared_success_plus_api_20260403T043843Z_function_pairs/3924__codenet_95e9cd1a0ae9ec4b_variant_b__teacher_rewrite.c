/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3924
 * Dataset record id: teacher::codenet_95e9cd1a0ae9ec4b_variant_b::grounded_direct_v1
 * sample_id: codenet_95e9cd1a0ae9ec4b_variant_b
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
int matrix_block_trend_score(const int *matrix, int rows, int cols, int nondecreasing, int *row_scores)
{
    if (matrix == 0 || row_scores == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int global_best = 0;

    for (int r = 0; r < rows - 1; ++r) {
        int width = cols - 1;
        int block_vals[cols - 1];
        int dp[cols - 1];

        for (int c = 0; c < width; ++c) {
            int p0 = r * cols + c;
            int p1 = p0 + cols;
            block_vals[c] = matrix[p0] + matrix[p0 + 1] + matrix[p1] + matrix[p1 + 1];
        }

        int row_best = 1;
        for (int i = 0; i < width; ++i) {
            dp[i] = 1;
            for (int j = 0; j < i; ++j) {
                int monotone_ok = nondecreasing ? (block_vals[j] <= block_vals[i])
                                                : (block_vals[j] >= block_vals[i]);
                if (monotone_ok) {
                    int candidate = dp[j] + 1;
                    if (candidate > dp[i]) {
                        dp[i] = candidate;
                    }
                }
            }
            if (dp[i] > row_best) {
                row_best = dp[i];
            }
        }

        row_scores[r] = row_best;
        if (row_best > global_best) {
            global_best = row_best;
        }
    }

    row_scores[rows - 1] = 0;
    return global_best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_trend_score(const int *matrix, int rows, int cols, int nondecreasing, int *row_scores)
{
    if (matrix == 0 || row_scores == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int global_best = 0;
    int width = cols - 1;

    for (int r = 0; r < rows - 1; ++r) {
        int block_vals[cols - 1];
        int dp[cols - 1];

        const int *top = matrix + r * cols;
        const int *bot = top + cols;

        int c = 0;
        while (c < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
            vint32m1_t vtop0 = __riscv_vle32_v_i32m1(top + c, vl);
            vint32m1_t vtop1 = __riscv_vle32_v_i32m1(top + c + 1, vl);
            vint32m1_t vbot0 = __riscv_vle32_v_i32m1(bot + c, vl);
            vint32m1_t vbot1 = __riscv_vle32_v_i32m1(bot + c + 1, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop0, vtop1, vl);
            vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vbot0, vbot1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);

            __riscv_vse32_v_i32m1(block_vals + c, vsum, vl);
            c += (int)vl;
        }

        int row_best = 1;
        for (int i = 0; i < width; ++i) {
            dp[i] = 1;
            if (i > 0) {
                int bvi = block_vals[i];
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)i);
                vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (int j = 0; j < i; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(i - j));
                    vint32m1_t vbj = __riscv_vle32_v_i32m1(block_vals + j, vl);
                    vint32m1_t vdpj = __riscv_vle32_v_i32m1(dp + j, vl);

                    vbool32_t allow;
                    if (nondecreasing) {
                        allow = __riscv_vmsle_vx_i32m1_b32(vbj, bvi, vl);
                    } else {
                        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vbj, bvi, vl);
                        allow = __riscv_vmnot_m_b32(lt, vl);
                    }

                    vbool32_t disallow = __riscv_vmnot_m_b32(allow, vl);
                    vdpj = __riscv_vmerge_vxm_i32m1(vdpj, 0, disallow, vl);
                    vbest = __riscv_vmax_vv_i32m1_tu(vbest, vbest, vdpj, vl);

                    j += (int)vl;
                }

                vint32m1_t vred_init = __riscv_vmv_v_x_i32m1(0, 1);
                vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vred_init, vlmax);
                int maxdp = __riscv_vmv_x_s_i32m1_i32(vred);
                dp[i] = maxdp + 1;
            }
            if (dp[i] > row_best) {
                row_best = dp[i];
            }
        }

        row_scores[r] = row_best;
        if (row_best > global_best) {
            global_best = row_best;
        }
    }

    row_scores[rows - 1] = 0;
    return global_best;
}
