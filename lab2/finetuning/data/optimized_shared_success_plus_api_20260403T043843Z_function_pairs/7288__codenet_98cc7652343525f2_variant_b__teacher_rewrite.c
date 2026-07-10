/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7288
 * Dataset record id: teacher::codenet_98cc7652343525f2_variant_b::grounded_direct_v1
 * sample_id: codenet_98cc7652343525f2_variant_b
 * split: test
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
int count_neighborhood_peaks(int rows, int cols, const int grid[rows][cols], int row_counts[rows], int threshold)
{
    int r = 0;
    while (r < rows) {
        row_counts[r] = 0;
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int total = 0;
    r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int cross_sum = grid[r][c] + grid[r - 1][c] + grid[r + 1][c] + grid[r][c - 1] + grid[r][c + 1];
            int corner_sum = grid[r - 1][c - 1] + grid[r - 1][c + 1] + grid[r + 1][c - 1] + grid[r + 1][c + 1];
            if (cross_sum - corner_sum / 2 >= threshold) {
                row_counts[r]++;
                total++;
            }
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_peaks(int rows, int cols, const int grid[rows][cols], int row_counts[rows], int threshold)
{
    int r = 0;
    while (r < rows) {
        row_counts[r] = 0;
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int vlmax_i = (int)vlmax;
    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    int total = 0;
    for (r = 1; r < rows - 1; ++r) {
        const int *row_up = &grid[r - 1][0];
        const int *row_mid = &grid[r][0];
        const int *row_dn = &grid[r + 1][0];
        int row_total = 0;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int c = 1;
        for (; c + vlmax_i <= cols - 1; c += vlmax_i) {
            size_t vl = vlmax;

            vint32m1_t v_mid   = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
            vint32m1_t v_up    = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            vint32m1_t v_dn    = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
            vint32m1_t v_left  = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);

            vint32m1_t v_ul = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
            vint32m1_t v_ur = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);
            vint32m1_t v_dl = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c - 1), vl);
            vint32m1_t v_dr = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c + 1), vl);

            vint32m1_t v_cross = __riscv_vadd_vv_i32m1(v_mid, v_up, vl);
            v_cross = __riscv_vadd_vv_i32m1(v_cross, v_dn, vl);
            v_cross = __riscv_vadd_vv_i32m1(v_cross, v_left, vl);
            v_cross = __riscv_vadd_vv_i32m1(v_cross, v_right, vl);

            vint32m1_t v_corner = __riscv_vadd_vv_i32m1(v_ul, v_ur, vl);
            v_corner = __riscv_vadd_vv_i32m1(v_corner, v_dl, vl);
            v_corner = __riscv_vadd_vv_i32m1(v_corner, v_dr, vl);

            vint32m1_t v_half = __riscv_vsra_vx_i32m1(v_corner, 1, vl);
            vint32m1_t v_lsb = __riscv_vand_vx_i32m1(v_corner, 1, vl);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(v_lsb, 0, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v_corner, 0, vl);
            vbool32_t mnegodd = __riscv_vmand_mm_b32(mneg, modd, vl);
            vint32m1_t vcorr = __riscv_vmerge_vxm_i32m1(vzero_max, 1, mnegodd, vl);
            v_half = __riscv_vadd_vv_i32m1(v_half, vcorr, vl);

            vint32m1_t v_score = __riscv_vsub_vv_i32m1(v_cross, v_half, vl);
            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v_score, threshold, vl);
            vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);
            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero_max, 1, mge, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
        row_total += __riscv_vmv_x_s_i32m1_i32(vsum);

        for (; c < cols - 1; ++c) {
            int cross_sum = row_mid[c] + row_up[c] + row_dn[c] + row_mid[c - 1] + row_mid[c + 1];
            int corner_sum = row_up[c - 1] + row_up[c + 1] + row_dn[c - 1] + row_dn[c + 1];
            if (cross_sum - corner_sum / 2 >= threshold) {
                row_total++;
            }
        }

        row_counts[r] = row_total;
        total += row_total;
    }

    return total;
}
