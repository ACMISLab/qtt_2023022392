/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4923
 * Dataset record id: teacher::codenet_c09860f84329929a_variant_b::grounded_direct_v1
 * sample_id: codenet_c09860f84329929a_variant_b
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
int build_neighbor_conflict_map(const int grid[16][16], int conflict[16][16]) {
    int total_conflicts = 0;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            int center = grid[r][c];
            int local_conflicts = 0;
            int r_start = (r > 0) ? (r - 1) : r;
            int r_end = (r < 15) ? (r + 1) : r;
            int c_start = (c > 0) ? (c - 1) : c;
            int c_end = (c < 15) ? (c + 1) : c;

            for (int rr = r_start; rr <= r_end; ++rr) {
                for (int cc = c_start; cc <= c_end; ++cc) {
                    if ((rr != r || cc != c) && grid[rr][cc] == center) {
                        local_conflicts++;
                    }
                }
            }

            conflict[r][c] = local_conflicts;
            total_conflicts += local_conflicts;
        }
    }
    return total_conflicts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighbor_conflict_map(const int grid[16][16], int conflict[16][16])
{
    const size_t vl = __riscv_vsetvl_e32m8(16);
    const vuint32m8_t vidx = __riscv_vid_v_u32m8(vl);
    const vbool4_t m_not_first = __riscv_vmsne_vx_u32m8_b4(vidx, 0u, vl);
    const vbool4_t m_not_last = __riscv_vmsltu_vx_u32m8_b4(vidx, 15u, vl);

    vint32m8_t vtotal = __riscv_vmv_v_x_i32m8(0, vl);

    for (int r = 0; r < 16; ++r) {
        const int32_t *center_row = (const int32_t *)grid[r];
        const vint32m8_t vcenter = __riscv_vle32_v_i32m8(center_row, vl);
        vint32m8_t vcount = __riscv_vmv_v_x_i32m8(0, vl);

        {
            const vint32m8_t vleft = __riscv_vslide1up_vx_i32m8(vcenter, 0, vl);
            vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vleft, vcenter, vl);
            m = __riscv_vmand_mm_b4(m, m_not_first, vl);
            vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
        }

        {
            const vint32m8_t vright = __riscv_vslide1down_vx_i32m8(vcenter, 0, vl);
            vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vright, vcenter, vl);
            m = __riscv_vmand_mm_b4(m, m_not_last, vl);
            vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
        }

        if (r > 0) {
            const int32_t *up_row = (const int32_t *)grid[r - 1];
            const vint32m8_t vup = __riscv_vle32_v_i32m8(up_row, vl);

            {
                const vint32m8_t vup_left = __riscv_vslide1up_vx_i32m8(vup, 0, vl);
                vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vup_left, vcenter, vl);
                m = __riscv_vmand_mm_b4(m, m_not_first, vl);
                vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
            }

            {
                const vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vup, vcenter, vl);
                vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
            }

            {
                const vint32m8_t vup_right = __riscv_vslide1down_vx_i32m8(vup, 0, vl);
                vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vup_right, vcenter, vl);
                m = __riscv_vmand_mm_b4(m, m_not_last, vl);
                vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
            }
        }

        if (r < 15) {
            const int32_t *down_row = (const int32_t *)grid[r + 1];
            const vint32m8_t vdown = __riscv_vle32_v_i32m8(down_row, vl);

            {
                const vint32m8_t vdown_left = __riscv_vslide1up_vx_i32m8(vdown, 0, vl);
                vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vdown_left, vcenter, vl);
                m = __riscv_vmand_mm_b4(m, m_not_first, vl);
                vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
            }

            {
                const vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vdown, vcenter, vl);
                vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
            }

            {
                const vint32m8_t vdown_right = __riscv_vslide1down_vx_i32m8(vdown, 0, vl);
                vbool4_t m = __riscv_vmseq_vv_i32m8_b4(vdown_right, vcenter, vl);
                m = __riscv_vmand_mm_b4(m, m_not_last, vl);
                vcount = __riscv_vadd_vx_i32m8_m(m, vcount, 1, vl);
            }
        }

        __riscv_vse32_v_i32m8((int32_t *)conflict[r], vcount, vl);
        vtotal = __riscv_vadd_vv_i32m8(vtotal, vcount, vl);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m8_i32m1(vtotal, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
