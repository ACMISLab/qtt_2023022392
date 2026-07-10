/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4225
 * Dataset record id: teacher::codenet_a1f5a2f1855b8a71_variant_b::grounded_direct_v1
 * sample_id: codenet_a1f5a2f1855b8a71_variant_b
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
int build_pythagorean_heatmap(const int *matrix, int rows, int cols, int *heatmap) {
    int total_hits = 0;
    int total_cells = rows * cols;

    for (int i = 0; i < total_cells; ++i) {
        heatmap[i] = 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            int up = matrix[idx - cols];
            int down = matrix[idx + cols];
            int left = matrix[idx - 1];
            int right = matrix[idx + 1];
            long long center_sq = (long long)matrix[idx] * (long long)matrix[idx];

            int hits = 0;
            if (center_sq == (long long)up * up + (long long)left * left) ++hits;
            if (center_sq == (long long)up * up + (long long)right * right) ++hits;
            if (center_sq == (long long)down * down + (long long)left * left) ++hits;
            if (center_sq == (long long)down * down + (long long)right * right) ++hits;

            if (hits > 0) {
                int neighborhood_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int base = (r + dr) * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        neighborhood_sum += matrix[base + (c + dc)];
                    }
                }
                heatmap[idx] = neighborhood_sum * hits;
                total_hits += hits;
            }
        }
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_pythagorean_heatmap(const int *matrix, int rows, int cols, int *heatmap)
{
    int total_cells = rows * cols;

    int i = 0;
    while (i < total_cells) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(heatmap + i), vzero, vl);
        i += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint64m2_t vone_u64 = __riscv_vmv_v_x_u64m2(1, vl);
    const vuint64m1_t vzero_u64m1 = __riscv_vmv_v_x_u64m1(0, 1);

    const vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);

    vuint64m2_t vtotal_hits = __riscv_vmv_v_x_u64m2(0, vl);

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *up_row = (const int32_t *)(matrix + (r - 1) * cols);
        const int32_t *mid_row = (const int32_t *)(matrix + r * cols);
        const int32_t *down_row = (const int32_t *)(matrix + (r + 1) * cols);
        int32_t *heat_row = (int32_t *)(heatmap + r * cols);

        for (int c = 1; c < cols - 1; c += (int)vl) {
            const int rem = (cols - 1) - c;
            vbool32_t m_active;
            if ((size_t)rem < vl) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vl);
            } else {
                m_active = __riscv_vmset_m_b32(vl);
            }

            const vint32m1_t vcenter = __riscv_vle32_v_i32m1_m(m_active, mid_row + c, vl);
            const vint32m1_t vup = __riscv_vle32_v_i32m1_m(m_active, up_row + c, vl);
            const vint32m1_t vdown = __riscv_vle32_v_i32m1_m(m_active, down_row + c, vl);
            const vint32m1_t vleft = __riscv_vle32_v_i32m1_m(m_active, mid_row + c - 1, vl);
            const vint32m1_t vright = __riscv_vle32_v_i32m1_m(m_active, mid_row + c + 1, vl);

            const vint64m2_t center_sq = __riscv_vwmul_vv_i64m2(vcenter, vcenter, vl);
            const vint64m2_t up_sq = __riscv_vwmul_vv_i64m2(vup, vup, vl);
            const vint64m2_t down_sq = __riscv_vwmul_vv_i64m2(vdown, vdown, vl);
            const vint64m2_t left_sq = __riscv_vwmul_vv_i64m2(vleft, vleft, vl);
            const vint64m2_t right_sq = __riscv_vwmul_vv_i64m2(vright, vright, vl);

            vbool32_t m0 = __riscv_vmseq_vv_i64m2_b32(center_sq, __riscv_vadd_vv_i64m2(up_sq, left_sq, vl), vl);
            vbool32_t m1 = __riscv_vmseq_vv_i64m2_b32(center_sq, __riscv_vadd_vv_i64m2(up_sq, right_sq, vl), vl);
            vbool32_t m2 = __riscv_vmseq_vv_i64m2_b32(center_sq, __riscv_vadd_vv_i64m2(down_sq, left_sq, vl), vl);
            vbool32_t m3 =
                __riscv_vmseq_vv_i64m2_b32(center_sq, __riscv_vadd_vv_i64m2(down_sq, right_sq, vl), vl);

            m0 = __riscv_vmand_mm_b32(m0, m_active, vl);
            m1 = __riscv_vmand_mm_b32(m1, m_active, vl);
            m2 = __riscv_vmand_mm_b32(m2, m_active, vl);
            m3 = __riscv_vmand_mm_b32(m3, m_active, vl);

            vint32m1_t vhits = vzero_i32;
            vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero_i32, 1, m0, vl), vl);
            vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero_i32, 1, m1, vl), vl);
            vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero_i32, 1, m2, vl), vl);
            vhits = __riscv_vadd_vv_i32m1(vhits, __riscv_vmerge_vxm_i32m1(vzero_i32, 1, m3, vl), vl);

            const vint32m1_t up_l = __riscv_vle32_v_i32m1_m(m_active, up_row + c - 1, vl);
            const vint32m1_t up_r = __riscv_vle32_v_i32m1_m(m_active, up_row + c + 1, vl);
            const vint32m1_t down_l = __riscv_vle32_v_i32m1_m(m_active, down_row + c - 1, vl);
            const vint32m1_t down_r = __riscv_vle32_v_i32m1_m(m_active, down_row + c + 1, vl);

            vint32m1_t sum_u = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(up_l, vup, vl), up_r, vl);
            vint32m1_t sum_m = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vleft, vcenter, vl), vright, vl);
            vint32m1_t sum_d = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(down_l, vdown, vl), down_r, vl);
            vint32m1_t neighborhood = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(sum_u, sum_m, vl), sum_d, vl);

            vint32m1_t vheat = __riscv_vmul_vv_i32m1(neighborhood, vhits, vl);
            const vbool32_t m_hits = __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(vhits, 0, vl), m_active, vl);
            __riscv_vse32_v_i32m1_m(m_hits, heat_row + c, vheat, vl);

            vtotal_hits = __riscv_vadd_vv_u64m2_m(m0, vtotal_hits, vone_u64, vl);
            vtotal_hits = __riscv_vadd_vv_u64m2_m(m1, vtotal_hits, vone_u64, vl);
            vtotal_hits = __riscv_vadd_vv_u64m2_m(m2, vtotal_hits, vone_u64, vl);
            vtotal_hits = __riscv_vadd_vv_u64m2_m(m3, vtotal_hits, vone_u64, vl);
        }
    }

    vuint64m1_t vtotal_red = __riscv_vredsum_vs_u64m2_u64m1(vtotal_hits, vzero_u64m1, vl);
    return (int)__riscv_vmv_x_s_u64m1_u64(vtotal_red);
}
