/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7109
 * Dataset record id: teacher::codenet_d18e76a525131240_variant_b::grounded_direct_v1
 * sample_id: codenet_d18e76a525131240_variant_b
 * split: val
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
int compute_min_vertical_seam(const int *energy, int rows, int cols, int *dp, int *parent, int *seam)
{
    if (!energy || !dp || !parent || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int c = 0; c < cols; ++c) {
        dp[c] = energy[c];
        parent[c] = c;
    }

    for (int r = 1; r < rows; ++r) {
        int row_base = r * cols;
        int prev_base = (r - 1) * cols;

        for (int c = 0; c < cols; ++c) {
            int best_col = c;
            int best_cost = dp[prev_base + c];

            if (c > 0) {
                int left_cost = dp[prev_base + c - 1];
                if (left_cost < best_cost) {
                    best_cost = left_cost;
                    best_col = c - 1;
                }
            }

            if (c + 1 < cols) {
                int right_cost = dp[prev_base + c + 1];
                if (right_cost < best_cost) {
                    best_cost = right_cost;
                    best_col = c + 1;
                }
            }

            dp[row_base + c] = energy[row_base + c] + best_cost;
            parent[row_base + c] = best_col;
        }
    }

    int last_row = (rows - 1) * cols;
    int end_col = 0;
    int min_cost = dp[last_row];

    for (int c = 1; c < cols; ++c) {
        if (dp[last_row + c] < min_cost) {
            min_cost = dp[last_row + c];
            end_col = c;
        }
    }

    if (seam) {
        seam[rows - 1] = end_col;
        for (int r = rows - 1; r > 0; --r) {
            int c = seam[r];
            seam[r - 1] = parent[r * cols + c];
        }
    }

    return min_cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_min_vertical_seam(const int *energy, int rows, int cols, int *dp, int *parent, int *seam)
{
    if (!energy || !dp || !parent || rows <= 0 || cols <= 0) {
        return -1;
    }

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v_energy0 = __riscv_vle32_v_i32m1((const int32_t *)(energy + c), vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + c), v_energy0, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(parent + c), vcol, vl);
        c += (int)vl;
    }

    for (int r = 1; r < rows; ++r) {
        int row_base = r * cols;
        int prev_base = (r - 1) * cols;

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const int *dp_prev = dp + prev_base;
            const int *dp_prev_c = dp_prev + c;

            vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)dp_prev_c, vl);
            int left_scalar = (c > 0) ? dp_prev[c - 1] : 0x7fffffff;
            int right_scalar = (c + (int)vl < cols) ? dp_prev[c + (int)vl] : 0x7fffffff;
            vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vcenter, left_scalar, vl);
            vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vcenter, right_scalar, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);

            vint32m1_t vbest_cost = vcenter;
            vuint32m1_t vbest_col = vcol;

            vbool32_t mleft = __riscv_vmslt_vv_i32m1_b32(vleft, vbest_cost, vl);
            vbest_cost = __riscv_vmerge_vvm_i32m1(vbest_cost, vleft, mleft, vl);
            vuint32m1_t vcol_left = __riscv_vsub_vx_u32m1(vcol, 1u, vl);
            vbest_col = __riscv_vmerge_vvm_u32m1(vbest_col, vcol_left, mleft, vl);

            vbool32_t mright = __riscv_vmslt_vv_i32m1_b32(vright, vbest_cost, vl);
            vbest_cost = __riscv_vmerge_vvm_i32m1(vbest_cost, vright, mright, vl);
            vuint32m1_t vcol_right = __riscv_vadd_vx_u32m1(vcol, 1u, vl);
            vbest_col = __riscv_vmerge_vvm_u32m1(vbest_col, vcol_right, mright, vl);

            vint32m1_t v_energy = __riscv_vle32_v_i32m1((const int32_t *)(energy + row_base + c), vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_energy, vbest_cost, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp + row_base + c), v_sum, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(parent + row_base + c), vbest_col, vl);

            c += (int)vl;
        }
    }

    int last_row = (rows - 1) * cols;
    int end_col = 0;
    int min_cost = 0x7fffffff;
    c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)(dp + last_row + c), vl);
        vint32m1_t vinit = __riscv_vmv_s_x_i32m1(min_cost, vl);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vdp, vinit, vl);
        int local_min = __riscv_vmv_x_s_i32m1_i32(vred);
        if (local_min < min_cost) {
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdp, local_min, vl);
            long pos = __riscv_vfirst_m_b32(meq, vl);
            if (pos >= 0) {
                min_cost = local_min;
                end_col = c + (int)pos;
            }
        }
        c += (int)vl;
    }

    if (seam) {
        seam[rows - 1] = end_col;
        for (int r = rows - 1; r > 0; --r) {
            int col = seam[r];
            seam[r - 1] = parent[r * cols + col];
        }
    }

    return min_cost;
}
