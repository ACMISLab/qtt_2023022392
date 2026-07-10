/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3463
 * Dataset record id: teacher::codenet_8372a61fdbaf2553_variant_b::grounded_direct_v1
 * sample_id: codenet_8372a61fdbaf2553_variant_b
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
int summarize_grid_labels_blocked(const int *grid, int rows, int cols, int label_cap, int *counts, int *neighbor_sum) {
    for (int i = 0; i < label_cap; ++i) {
        counts[i] = 0;
        neighbor_sum[i] = 0;
    }

    int valid_cells = 0;
    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row_base + c;
                    int v = grid[idx];
                    if (v < 0 || v >= label_cap) {
                        continue;
                    }

                    counts[v] += 1;
                    valid_cells += 1;

                    int same_neighbors = 0;
                    if (r > 0 && grid[idx - cols] == v) same_neighbors++;
                    if (r + 1 < rows && grid[idx + cols] == v) same_neighbors++;
                    if (c > 0 && grid[idx - 1] == v) same_neighbors++;
                    if (c + 1 < cols && grid[idx + 1] == v) same_neighbors++;
                    neighbor_sum[v] += same_neighbors;
                }
            }
        }
    }

    return valid_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_grid_labels_blocked(const int *grid, int rows, int cols, int label_cap, int *counts, int *neighbor_sum)
{
    int i = 0;
    while (i < label_cap) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(label_cap - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(counts + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(neighbor_sum + i), vz, vl);
        i += (int)vl;
    }

    int valid_cells = 0;
    for (int r = 0; r < rows; ++r) {
        const int *rowp = grid + (ptrdiff_t)r * (ptrdiff_t)cols;
        const int *row_n = rowp - cols;
        const int *row_s = rowp + cols;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const int *p = rowp + c;

            vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vc, 0, vl);
            vbool32_t m_ltcap = __riscv_vmslt_vx_i32m1_b32(vc, label_cap, vl);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_ltcap, vl);

            if (__riscv_vcpop_m_b32(m_valid, vl) == 0) {
                c += (int)vl;
                continue;
            }

            vint32m1_t vsame = __riscv_vmv_v_x_i32m1(0, vl);

            if (r > 0) {
                vint32m1_t vn = __riscv_vle32_v_i32m1((const int32_t *)(row_n + c), vl);
                vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vc, vn, vl);
                m_eq = __riscv_vmand_mm_b32(m_eq, m_valid, vl);
                vsame = __riscv_vadd_vx_i32m1_m(m_eq, vsame, 1, vl);
            }
            if (r + 1 < rows) {
                vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(row_s + c), vl);
                vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vc, vs, vl);
                m_eq = __riscv_vmand_mm_b32(m_eq, m_valid, vl);
                vsame = __riscv_vadd_vx_i32m1_m(m_eq, vsame, 1, vl);
            }

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            int prev = (c > 0) ? p[-1] : 0;
            vint32m1_t vwest = __riscv_vslide1up_vx_i32m1(vc, prev, vl);
            vbool32_t m_eqw = __riscv_vmseq_vv_i32m1_b32(vc, vwest, vl);
            if (c == 0) {
                vbool32_t m_lane = __riscv_vmsne_vx_u32m1_b32(vid, 0, vl);
                m_eqw = __riscv_vmand_mm_b32(m_eqw, m_lane, vl);
            }
            m_eqw = __riscv_vmand_mm_b32(m_eqw, m_valid, vl);
            vsame = __riscv_vadd_vx_i32m1_m(m_eqw, vsame, 1, vl);

            int next = (c + (int)vl < cols) ? p[vl] : 0;
            vint32m1_t veast = __riscv_vslide1down_vx_i32m1(vc, next, vl);
            vbool32_t m_eqe = __riscv_vmseq_vv_i32m1_b32(vc, veast, vl);
            unsigned limit_e = (unsigned)(cols - c - 1);
            vbool32_t m_lane_e = __riscv_vmsltu_vx_u32m1_b32(vid, limit_e, vl);
            m_eqe = __riscv_vmand_mm_b32(m_eqe, m_lane_e, vl);
            m_eqe = __riscv_vmand_mm_b32(m_eqe, m_valid, vl);
            vsame = __riscv_vadd_vx_i32m1_m(m_eqe, vsame, 1, vl);

            vbool32_t m_rem = m_valid;
            while (__riscv_vcpop_m_b32(m_rem, vl) != 0) {
                size_t first = (size_t)__riscv_vfirst_m_b32(m_rem, vl);
                vint32m1_t v_first = __riscv_vslidedown_vx_i32m1(vc, first, vl);
                int lbl = __riscv_vmv_x_s_i32m1_i32(v_first);

                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vc, lbl, vl);
                vbool32_t m_same = __riscv_vmand_mm_b32(m_rem, m_eq, vl);

                int cnt = (int)__riscv_vcpop_m_b32(m_same, vl);
                counts[lbl] += cnt;
                valid_cells += cnt;

                int neigh = 0;
                vbool32_t m1 = __riscv_vmand_mm_b32(m_same, __riscv_vmseq_vx_i32m1_b32(vsame, 1, vl), vl);
                neigh += (int)__riscv_vcpop_m_b32(m1, vl);
                vbool32_t m2 = __riscv_vmand_mm_b32(m_same, __riscv_vmseq_vx_i32m1_b32(vsame, 2, vl), vl);
                neigh += 2 * (int)__riscv_vcpop_m_b32(m2, vl);
                vbool32_t m3 = __riscv_vmand_mm_b32(m_same, __riscv_vmseq_vx_i32m1_b32(vsame, 3, vl), vl);
                neigh += 3 * (int)__riscv_vcpop_m_b32(m3, vl);
                vbool32_t m4 = __riscv_vmand_mm_b32(m_same, __riscv_vmseq_vx_i32m1_b32(vsame, 4, vl), vl);
                neigh += 4 * (int)__riscv_vcpop_m_b32(m4, vl);
                neighbor_sum[lbl] += neigh;

                m_rem = __riscv_vmand_mm_b32(m_rem, __riscv_vmnot_m_b32(m_same, vl), vl);
            }

            c += (int)vl;
        }
    }

    return valid_cells;
}
