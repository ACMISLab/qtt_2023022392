/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4614
 * Dataset record id: teacher::codenet_b27f7097f15c880d_variant_b::grounded_direct_v1
 * sample_id: codenet_b27f7097f15c880d_variant_b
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
int matrix_pick_budget_dp(const int *matrix, int rows, int cols, int max_pick, int budget, int *dp) {
    if (!matrix || !dp || rows <= 0 || cols <= 0 || max_pick < 0 || budget < 0) {
        return 0;
    }

    const int neg_inf = -1073741824;
    int stride = budget + 1;

    for (int pick = 0; pick <= max_pick; ++pick) {
        for (int b = 0; b <= budget; ++b) {
            dp[pick * stride + b] = (pick == 0 && b == 0) ? 0 : neg_inf;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = matrix[idx];
            int neighborhood = v;

            if (r > 0) {
                neighborhood += matrix[idx - cols];
            }
            if (c > 0) {
                neighborhood += matrix[idx - 1];
            }
            if (r > 0 && c > 0) {
                neighborhood += matrix[idx - cols - 1];
            }

            int cost = (v < 0) ? -v : v;
            if (cost > budget) {
                continue;
            }

            for (int pick = max_pick; pick >= 1; --pick) {
                for (int b = budget; b >= cost; --b) {
                    int prev = dp[(pick - 1) * stride + (b - cost)];
                    if (prev == neg_inf) {
                        continue;
                    }

                    int candidate = prev + neighborhood;
                    int *slot = &dp[pick * stride + b];
                    if (candidate > *slot) {
                        *slot = candidate;
                    }
                }
            }
        }
    }

    int best = neg_inf;
    for (int b = 0; b <= budget; ++b) {
        int value = dp[max_pick * stride + b];
        if (value > best) {
            best = value;
        }
    }

    return (best == neg_inf) ? 0 : best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_pick_budget_dp(const int *matrix, int rows, int cols, int max_pick, int budget, int *dp)
{
    if (!matrix || !dp || rows <= 0 || cols <= 0 || max_pick < 0 || budget < 0) {
        return 0;
    }

    const int neg_inf = -1073741824;
    int stride = budget + 1;

    for (int pick = 0; pick <= max_pick; ++pick) {
        int *row = dp + pick * stride;
        for (int b = 0; b <= budget; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(budget - b + 1));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(neg_inf, vl);
            __riscv_vse32_v_i32m1(row + b, vfill, vl);
            b += (int)vl;
        }
    }
    dp[0] = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = matrix[idx];
            int neighborhood = v;

            if (r > 0) {
                neighborhood += matrix[idx - cols];
            }
            if (c > 0) {
                neighborhood += matrix[idx - 1];
            }
            if (r > 0 && c > 0) {
                neighborhood += matrix[idx - cols - 1];
            }

            int cost = (v < 0) ? -v : v;
            if (cost > budget) {
                continue;
            }

            for (int pick = max_pick; pick >= 1; --pick) {
                int *dst_row = dp + pick * stride;
                const int *src_row = dp + (pick - 1) * stride;

                for (int b = cost; b <= budget; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(budget - b + 1));

                    vint32m1_t vprev = __riscv_vle32_v_i32m1(src_row + (b - cost), vl);
                    vint32m1_t vslot = __riscv_vle32_v_i32m1(dst_row + b, vl);

                    vbool32_t m_valid = __riscv_vmsne_vx_i32m1_b32(vprev, neg_inf, vl);
                    vint32m1_t vprev_nz = __riscv_vmerge_vxm_i32m1(vprev, 0, m_valid, vl);
                    vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev_nz, neighborhood, vl);

                    vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vcand, vslot, vl);
                    vbool32_t m_upd = __riscv_vmand_mm_b32(m_valid, m_gt, vl);
                    __riscv_vse32_v_i32m1_m(m_upd, (int32_t *)(dst_row + b), vcand, vl);

                    b += (int)vl;
                }
            }
        }
    }

    int best = neg_inf;
    const int *last_row = dp + max_pick * stride;
    for (int b = 0; b <= budget; ++b) {
        int value = last_row[b];
        if (value > best) {
            best = value;
        }
    }

    return (best == neg_inf) ? 0 : best;
}
