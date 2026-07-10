/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4469
 * Dataset record id: teacher::codenet_ac51e2049feccddf_variant_b::grounded_direct_v1
 * sample_id: codenet_ac51e2049feccddf_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int grid_layered_accumulate(const int *grid, int rows, int cols,
                            int *order, int *neighbor_sum,
                            int *indegree, unsigned char *selected)
{
    int n;
    int r, c, k, step;
    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };

    if (grid == 0 || order == 0 || neighbor_sum == 0 || indegree == 0 || selected == 0) {
        return -1;
    }
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    n = rows * cols;
    for (k = 0; k < n; ++k) {
        indegree[k] = 0;
        neighbor_sum[k] = 0;
        selected[k] = 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = grid[idx];
            for (k = 0; k < 4; ++k) {
                int nr = r + dr[k];
                int nc = c + dc[k];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int nidx = nr * cols + nc;
                    if (grid[nidx] < v) {
                        indegree[idx]++;
                    }
                }
            }
        }
    }

    for (step = 0; step < n; ++step) {
        int best = -1;
        int best_value = 0;

        for (k = 0; k < n; ++k) {
            if (!selected[k] && indegree[k] == 0) {
                if (best < 0 || grid[k] < best_value ||
                    (grid[k] == best_value && neighbor_sum[k] > neighbor_sum[best]) ||
                    (grid[k] == best_value && neighbor_sum[k] == neighbor_sum[best] && k < best)) {
                    best = k;
                    best_value = grid[k];
                }
            }
        }

        if (best < 0) {
            return step;
        }

        selected[best] = 1;
        order[step] = best;

        r = best / cols;
        c = best - r * cols;
        for (k = 0; k < 4; ++k) {
            int nr = r + dr[k];
            int nc = c + dc[k];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * cols + nc;
                if (!selected[nidx] && grid[nidx] > grid[best]) {
                    indegree[nidx]--;
                    neighbor_sum[nidx] += grid[best];
                }
            }
        }
    }

    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_layered_accumulate(const int *grid, int rows, int cols,
                            int *order, int *neighbor_sum,
                            int *indegree, unsigned char *selected)
{
    int n;
    int r, c, k, step;
    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };

    if (grid == 0 || order == 0 || neighbor_sum == 0 || indegree == 0 || selected == 0) {
        return -1;
    }
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    n = rows * cols;

    for (k = 0; k < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - k));
        vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4(indegree + k, vzero32, vl);
        __riscv_vse32_v_i32m4(neighbor_sum + k, vzero32, vl);

        (void)__riscv_vsetvl_e8m1(vl);
        vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(selected + k, vzero8, vl);
        k += (int)vl;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = grid[idx];
            for (k = 0; k < 4; ++k) {
                int nr = r + dr[k];
                int nc = c + dc[k];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int nidx = nr * cols + nc;
                    if (grid[nidx] < v) {
                        indegree[idx]++;
                    }
                }
            }
        }
    }

    for (step = 0; step < n; ++step) {
        const int i32_max = 2147483647;
        const int i32_min = (-2147483647 - 1);

        size_t vl = __riscv_vsetvl_e32m4((size_t)n);
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);

        vint32m4_t vbest_grid = __riscv_vmv_v_x_i32m4(i32_max, vl);
        vint32m4_t vbest_nsum = __riscv_vmv_v_x_i32m4(i32_min, vl);
        vuint32m4_t vbest_idx = __riscv_vmv_v_x_u32m4((uint32_t)0xFFFFFFFFu, vl);

        for (k = 0; k < n; k += (int)vl) {
            size_t remaining = (size_t)(n - k);
            vbool8_t m_valid = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)remaining, vl);

            (void)__riscv_vsetvl_e8m1(vl);
            vuint8m1_t vsel = __riscv_vle8_v_u8m1_m(m_valid, selected + k, vl);
            vbool8_t m_sel0 = __riscv_vmseq_vx_u8m1_b8(vsel, 0, vl);

            (void)__riscv_vsetvl_e32m4(vl);
            vint32m4_t vdeg = __riscv_vle32_v_i32m4_m(m_valid, indegree + k, vl);
            vbool8_t m_deg0 = __riscv_vmseq_vx_i32m4_b8(vdeg, 0, vl);
            vbool8_t m_elig = __riscv_vmand_mm_b8(m_sel0, m_deg0, vl);
            m_elig = __riscv_vmand_mm_b8(m_elig, m_valid, vl);

            vint32m4_t vgrid = __riscv_vle32_v_i32m4_m(m_valid, grid + k, vl);
            vint32m4_t vnsum = __riscv_vle32_v_i32m4_m(m_valid, neighbor_sum + k, vl);
            vuint32m4_t vidx = __riscv_vadd_vx_u32m4(vid, (uint32_t)k, vl);

            vbool8_t m_grid_lt = __riscv_vmslt_vv_i32m4_b8(vgrid, vbest_grid, vl);
            vbool8_t m_grid_eq = __riscv_vmseq_vv_i32m4_b8(vgrid, vbest_grid, vl);
            vbool8_t m_nsum_gt = __riscv_vmslt_vv_i32m4_b8(vbest_nsum, vnsum, vl);
            vbool8_t m_nsum_eq = __riscv_vmseq_vv_i32m4_b8(vnsum, vbest_nsum, vl);
            vbool8_t m_idx_lt = __riscv_vmsltu_vv_u32m4_b8(vidx, vbest_idx, vl);

            vbool8_t m_nsum_tie = __riscv_vmand_mm_b8(m_nsum_eq, m_idx_lt, vl);
            vbool8_t m_nsum_better = __riscv_vmor_mm_b8(m_nsum_gt, m_nsum_tie, vl);
            vbool8_t m_tie = __riscv_vmand_mm_b8(m_grid_eq, m_nsum_better, vl);
            vbool8_t m_better = __riscv_vmor_mm_b8(m_grid_lt, m_tie, vl);
            m_better = __riscv_vmand_mm_b8(m_better, m_elig, vl);

            vbest_grid = __riscv_vmerge_vvm_i32m4(vbest_grid, vgrid, m_better, vl);
            vbest_nsum = __riscv_vmerge_vvm_i32m4(vbest_nsum, vnsum, m_better, vl);
            vbest_idx = __riscv_vmerge_vvm_u32m4(vbest_idx, vidx, m_better, vl);
        }

        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m4_t vgrid_s = __riscv_vslidedown_vx_i32m4(vbest_grid, offset, vl);
            vint32m4_t vnsum_s = __riscv_vslidedown_vx_i32m4(vbest_nsum, offset, vl);
            vuint32m4_t vidx_s = __riscv_vslidedown_vx_u32m4(vbest_idx, offset, vl);

            vbool8_t m_lane = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)(vl - offset), vl);
            vbool8_t m_grid_lt = __riscv_vmslt_vv_i32m4_b8(vgrid_s, vbest_grid, vl);
            vbool8_t m_grid_eq = __riscv_vmseq_vv_i32m4_b8(vgrid_s, vbest_grid, vl);
            vbool8_t m_nsum_gt = __riscv_vmslt_vv_i32m4_b8(vbest_nsum, vnsum_s, vl);
            vbool8_t m_nsum_eq = __riscv_vmseq_vv_i32m4_b8(vnsum_s, vbest_nsum, vl);
            vbool8_t m_idx_lt = __riscv_vmsltu_vv_u32m4_b8(vidx_s, vbest_idx, vl);

            vbool8_t m_nsum_tie = __riscv_vmand_mm_b8(m_nsum_eq, m_idx_lt, vl);
            vbool8_t m_nsum_better = __riscv_vmor_mm_b8(m_nsum_gt, m_nsum_tie, vl);
            vbool8_t m_tie = __riscv_vmand_mm_b8(m_grid_eq, m_nsum_better, vl);
            vbool8_t m_better = __riscv_vmor_mm_b8(m_grid_lt, m_tie, vl);
            m_better = __riscv_vmand_mm_b8(m_better, m_lane, vl);

            vbest_grid = __riscv_vmerge_vvm_i32m4(vbest_grid, vgrid_s, m_better, vl);
            vbest_nsum = __riscv_vmerge_vvm_i32m4(vbest_nsum, vnsum_s, m_better, vl);
            vbest_idx = __riscv_vmerge_vvm_u32m4(vbest_idx, vidx_s, m_better, vl);
        }

        uint32_t best_u = 0xFFFFFFFFu;
        (void)__riscv_vsetvl_e32m4(1);
        __riscv_vse32_v_u32m4(&best_u, vbest_idx, 1);
        if (best_u == 0xFFFFFFFFu) {
            return step;
        }

        int best = (int)best_u;
        int best_value = grid[best];

        selected[best] = 1;
        order[step] = best;

        r = best / cols;
        c = best - r * cols;
        for (k = 0; k < 4; ++k) {
            int nr = r + dr[k];
            int nc = c + dc[k];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * cols + nc;
                if (!selected[nidx] && grid[nidx] > best_value) {
                    indegree[nidx]--;
                    neighbor_sum[nidx] += best_value;
                }
            }
        }
    }

    return n;
}
