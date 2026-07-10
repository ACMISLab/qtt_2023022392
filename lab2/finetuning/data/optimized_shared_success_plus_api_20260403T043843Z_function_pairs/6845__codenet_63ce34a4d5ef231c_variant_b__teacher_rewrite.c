/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6845
 * Dataset record id: teacher::codenet_63ce34a4d5ef231c_variant_b::grounded_direct_v1
 * sample_id: codenet_63ce34a4d5ef231c_variant_b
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
int score_matrix_neighbor_match(int rows, int cols, const int a[rows][cols], const int b[rows][cols]) {
    int score = 0;
    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int found = 0;
            for (int di = -1; di <= 1 && !found; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    if (di == 0 && dj == 0) {
                        continue;
                    }
                    int ni = i + di;
                    int nj = j + dj;
                    if (a[i][j] == b[ni][nj]) {
                        int lap_a = a[i - 1][j] + a[i + 1][j] + a[i][j - 1] + a[i][j + 1] - 4 * a[i][j];
                        int lap_b = b[i - 1][j] + b[i + 1][j] + b[i][j - 1] + b[i][j + 1] - 4 * b[i][j];
                        int d = lap_a - lap_b;
                        if (d < 0) {
                            d = -d;
                        }
                        score += (d == 0) ? 2 : 1;
                        found = 1;
                        break;
                    }
                }
            }

            if (!found) {
                int ring_a = a[i - 1][j] + a[i + 1][j] + a[i][j - 1] + a[i][j + 1];
                int ring_b = b[i - 1][j] + b[i + 1][j] + b[i][j - 1] + b[i][j + 1];
                int gap = ring_a - ring_b;
                if (gap < 0) {
                    gap = -gap;
                }
                score -= gap % 7;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_matrix_neighbor_match(int rows, int cols, const int a[rows][cols], const int b[rows][cols])
{
    if (rows < 3 || cols < 3) {
        return 0;
    }

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    vint32m1_t vacc = vzero;

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; j += (int)vl) {
            const size_t n = (size_t)(cols - 1 - j);
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)n, vl);
            const vbool32_t minv = __riscv_vmnot_m_b32(m, vl);

            const int32_t *a_c = (const int32_t *)&a[i][j];
            const int32_t *a_u = (const int32_t *)&a[i - 1][j];
            const int32_t *a_d = (const int32_t *)&a[i + 1][j];
            const int32_t *a_l = (const int32_t *)&a[i][j - 1];
            const int32_t *a_r = (const int32_t *)&a[i][j + 1];

            const int32_t *b_c = (const int32_t *)&b[i][j];
            const int32_t *b_u = (const int32_t *)&b[i - 1][j];
            const int32_t *b_d = (const int32_t *)&b[i + 1][j];
            const int32_t *b_l = (const int32_t *)&b[i][j - 1];
            const int32_t *b_r = (const int32_t *)&b[i][j + 1];

            const int32_t *b_ul = (const int32_t *)&b[i - 1][j - 1];
            const int32_t *b_ur = (const int32_t *)&b[i - 1][j + 1];
            const int32_t *b_dl = (const int32_t *)&b[i + 1][j - 1];
            const int32_t *b_dr = (const int32_t *)&b[i + 1][j + 1];

            vint32m1_t va_c = __riscv_vle32_v_i32m1_m(m, a_c, vl);
            vint32m1_t va_u = __riscv_vle32_v_i32m1_m(m, a_u, vl);
            vint32m1_t va_d = __riscv_vle32_v_i32m1_m(m, a_d, vl);
            vint32m1_t va_l = __riscv_vle32_v_i32m1_m(m, a_l, vl);
            vint32m1_t va_r = __riscv_vle32_v_i32m1_m(m, a_r, vl);

            vint32m1_t vb_c = __riscv_vle32_v_i32m1_m(m, b_c, vl);
            vint32m1_t vb_u = __riscv_vle32_v_i32m1_m(m, b_u, vl);
            vint32m1_t vb_d = __riscv_vle32_v_i32m1_m(m, b_d, vl);
            vint32m1_t vb_l = __riscv_vle32_v_i32m1_m(m, b_l, vl);
            vint32m1_t vb_r = __riscv_vle32_v_i32m1_m(m, b_r, vl);

            vint32m1_t vb_ul = __riscv_vle32_v_i32m1_m(m, b_ul, vl);
            vint32m1_t vb_ur = __riscv_vle32_v_i32m1_m(m, b_ur, vl);
            vint32m1_t vb_dl = __riscv_vle32_v_i32m1_m(m, b_dl, vl);
            vint32m1_t vb_dr = __riscv_vle32_v_i32m1_m(m, b_dr, vl);

            va_c = __riscv_vmerge_vxm_i32m1(va_c, 0, minv, vl);
            va_u = __riscv_vmerge_vxm_i32m1(va_u, 0, minv, vl);
            va_d = __riscv_vmerge_vxm_i32m1(va_d, 0, minv, vl);
            va_l = __riscv_vmerge_vxm_i32m1(va_l, 0, minv, vl);
            va_r = __riscv_vmerge_vxm_i32m1(va_r, 0, minv, vl);

            vb_c = __riscv_vmerge_vxm_i32m1(vb_c, 0, minv, vl);
            vb_u = __riscv_vmerge_vxm_i32m1(vb_u, 0, minv, vl);
            vb_d = __riscv_vmerge_vxm_i32m1(vb_d, 0, minv, vl);
            vb_l = __riscv_vmerge_vxm_i32m1(vb_l, 0, minv, vl);
            vb_r = __riscv_vmerge_vxm_i32m1(vb_r, 0, minv, vl);

            vb_ul = __riscv_vmerge_vxm_i32m1(vb_ul, 0, minv, vl);
            vb_ur = __riscv_vmerge_vxm_i32m1(vb_ur, 0, minv, vl);
            vb_dl = __riscv_vmerge_vxm_i32m1(vb_dl, 0, minv, vl);
            vb_dr = __riscv_vmerge_vxm_i32m1(vb_dr, 0, minv, vl);

            vbool32_t found = __riscv_vmseq_vv_i32m1_b32(va_c, vb_ul, vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va_c, vb_u, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va_c, vb_ur, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va_c, vb_l, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va_c, vb_r, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va_c, vb_dl, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va_c, vb_d, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va_c, vb_dr, vl), vl);
            found = __riscv_vmand_mm_b32(found, m, vl);

            const vint32m1_t va_ring = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(va_u, va_d, vl),
                                                            __riscv_vadd_vv_i32m1(va_l, va_r, vl), vl);
            const vint32m1_t vb_ring = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vb_u, vb_d, vl),
                                                            __riscv_vadd_vv_i32m1(vb_l, vb_r, vl), vl);

            const vint32m1_t va_lap = __riscv_vadd_vv_i32m1(va_ring, __riscv_vmul_vx_i32m1(va_c, -4, vl), vl);
            const vint32m1_t vb_lap = __riscv_vadd_vv_i32m1(vb_ring, __riscv_vmul_vx_i32m1(vb_c, -4, vl), vl);

            const vint32m1_t d0 = __riscv_vsub_vv_i32m1(va_lap, vb_lap, vl);
            const vint32m1_t d0_neg = __riscv_vneg_v_i32m1(d0, vl);
            const vint32m1_t dabs = __riscv_vmax_vv_i32m1(d0, d0_neg, vl);
            const vbool32_t md0 = __riscv_vmseq_vx_i32m1_b32(dabs, 0, vl);

            vint32m1_t vfound_score = __riscv_vmv_v_x_i32m1(1, vl);
            vfound_score = __riscv_vmerge_vxm_i32m1(vfound_score, 2, md0, vl);

            const vint32m1_t gap0 = __riscv_vsub_vv_i32m1(va_ring, vb_ring, vl);
            const vint32m1_t gap0_neg = __riscv_vneg_v_i32m1(gap0, vl);
            const vint32m1_t gapabs = __riscv_vmax_vv_i32m1(gap0, gap0_neg, vl);

            const vint32m1_t q7 = __riscv_vdiv_vx_i32m1(gapabs, 7, vl);
            const vint32m1_t rem7 = __riscv_vsub_vv_i32m1(gapabs, __riscv_vmul_vx_i32m1(q7, 7, vl), vl);
            const vint32m1_t vmiss_score = __riscv_vneg_v_i32m1(rem7, vl);

            const vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(vmiss_score, vfound_score, found, vl);
            const vint32m1_t contrib_masked = __riscv_vmerge_vvm_i32m1(vzero, contrib, m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, contrib_masked, vl);
        }
    }

    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vl);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
