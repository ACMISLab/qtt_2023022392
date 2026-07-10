/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7018
 * Dataset record id: teacher::codenet_aca468e4d986a282_variant_b::grounded_direct_v1
 * sample_id: codenet_aca468e4d986a282_variant_b
 * split: val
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
int neighborhood_overlap_penalty(const int *grid_a, const int *grid_b, int rows, int cols) {
    int neighbor_matches = 0;
    int exact_matches = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int v = grid_a[i * cols + j];

            if (v == grid_b[i * cols + j]) {
                exact_matches++;
            }

            int found_in_neighbor = 0;
            for (int di = -1; di <= 1 && !found_in_neighbor; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }

                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                        continue;
                    }

                    if (v == grid_b[ni * cols + nj]) {
                        found_in_neighbor = 1;
                        break;
                    }
                }
            }

            neighbor_matches += found_in_neighbor;
        }
    }

    return neighbor_matches - exact_matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_overlap_penalty(const int *grid_a, const int *grid_b, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return 0;

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t acc_exact = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t acc_neighbor = __riscv_vmv_v_x_u32m1(0, vl);

    const uint32_t ucols = (uint32_t)cols;
    const uint32_t ucols_m1 = (cols > 0) ? (uint32_t)(cols - 1) : 0u;

    for (int i = 0; i < rows; ++i) {
        const int32_t *row_a = (const int32_t *)grid_a + (ptrdiff_t)i * (ptrdiff_t)cols;
        const int32_t *row_b = (const int32_t *)grid_b + (ptrdiff_t)i * (ptrdiff_t)cols;
        const int32_t *row_bm = (i > 0) ? ((const int32_t *)grid_b + (ptrdiff_t)(i - 1) * (ptrdiff_t)cols) : 0;
        const int32_t *row_bp = (i + 1 < rows) ? ((const int32_t *)grid_b + (ptrdiff_t)(i + 1) * (ptrdiff_t)cols) : 0;

        for (int j = 0; j < cols; j += (int)vl) {
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vcol, ucols, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t va = __riscv_vle32_v_i32m1_m(m_active, row_a + j, vl);
            vint32m1_t vb0 = __riscv_vle32_v_i32m1_m(m_active, row_b + j, vl);

            vbool32_t m_exact = __riscv_vmseq_vv_i32m1_b32(va, vb0, vl);
            m_exact = __riscv_vmand_mm_b32(m_exact, m_active, vl);
            acc_exact = __riscv_vadd_vx_u32m1_m(m_exact, acc_exact, 1u, vl);

            vbool32_t m_left_ok = __riscv_vmsne_vx_u32m1_b32(vcol, 0u, vl);
            m_left_ok = __riscv_vmand_mm_b32(m_left_ok, m_active, vl);
            vbool32_t m_right_ok = __riscv_vmsltu_vx_u32m1_b32(vcol, ucols_m1, vl);
            m_right_ok = __riscv_vmand_mm_b32(m_right_ok, m_active, vl);

            vbool32_t m_found = __riscv_vmseq_vx_i32m1_b32(vzero, 1, vl);

            int fill_left = (j > 0) ? row_b[j - 1] : 0;
            int fill_right = (j + (int)vl < cols) ? row_b[j + (int)vl] : 0;
            vint32m1_t vb0_left = __riscv_vslide1up_vx_i32m1(vb0, fill_left, vl);
            vint32m1_t vb0_right = __riscv_vslide1down_vx_i32m1(vb0, fill_right, vl);

            vbool32_t m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vb0_left, vl);
            m_cmp = __riscv_vmand_mm_b32(m_cmp, m_left_ok, vl);
            m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);
            m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vb0_right, vl);
            m_cmp = __riscv_vmand_mm_b32(m_cmp, m_right_ok, vl);
            m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);

            if (row_bm) {
                vint32m1_t vbm = __riscv_vle32_v_i32m1_m(m_active, row_bm + j, vl);
                int bm_fill_left = (j > 0) ? row_bm[j - 1] : 0;
                int bm_fill_right = (j + (int)vl < cols) ? row_bm[j + (int)vl] : 0;
                vint32m1_t vbm_left = __riscv_vslide1up_vx_i32m1(vbm, bm_fill_left, vl);
                vint32m1_t vbm_right = __riscv_vslide1down_vx_i32m1(vbm, bm_fill_right, vl);

                m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vbm_left, vl);
                m_cmp = __riscv_vmand_mm_b32(m_cmp, m_left_ok, vl);
                m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);
                m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vbm, vl);
                m_cmp = __riscv_vmand_mm_b32(m_cmp, m_active, vl);
                m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);
                m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vbm_right, vl);
                m_cmp = __riscv_vmand_mm_b32(m_cmp, m_right_ok, vl);
                m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);
            }

            if (row_bp) {
                vint32m1_t vbp = __riscv_vle32_v_i32m1_m(m_active, row_bp + j, vl);
                int bp_fill_left = (j > 0) ? row_bp[j - 1] : 0;
                int bp_fill_right = (j + (int)vl < cols) ? row_bp[j + (int)vl] : 0;
                vint32m1_t vbp_left = __riscv_vslide1up_vx_i32m1(vbp, bp_fill_left, vl);
                vint32m1_t vbp_right = __riscv_vslide1down_vx_i32m1(vbp, bp_fill_right, vl);

                m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vbp_left, vl);
                m_cmp = __riscv_vmand_mm_b32(m_cmp, m_left_ok, vl);
                m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);
                m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vbp, vl);
                m_cmp = __riscv_vmand_mm_b32(m_cmp, m_active, vl);
                m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);
                m_cmp = __riscv_vmseq_vv_i32m1_b32(va, vbp_right, vl);
                m_cmp = __riscv_vmand_mm_b32(m_cmp, m_right_ok, vl);
                m_found = __riscv_vmor_mm_b32(m_found, m_cmp, vl);
            }

            m_found = __riscv_vmand_mm_b32(m_found, m_active, vl);
            acc_neighbor = __riscv_vadd_vx_u32m1_m(m_found, acc_neighbor, 1u, vl);
        }
    }

    vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
    vuint32m1_t red_exact = __riscv_vredsum_vs_u32m1_u32m1(acc_exact, vzero_u, vl);
    vuint32m1_t red_neighbor = __riscv_vredsum_vs_u32m1_u32m1(acc_neighbor, vzero_u, vl);
    uint32_t exact_matches = __riscv_vmv_x_s_u32m1_u32(red_exact);
    uint32_t neighbor_matches = __riscv_vmv_x_s_u32m1_u32(red_neighbor);

    return (int)neighbor_matches - (int)exact_matches;
}
