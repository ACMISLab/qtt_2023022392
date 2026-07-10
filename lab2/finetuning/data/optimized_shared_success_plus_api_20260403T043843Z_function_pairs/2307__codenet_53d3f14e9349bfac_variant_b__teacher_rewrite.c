/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2307
 * Dataset record id: teacher::codenet_53d3f14e9349bfac_variant_b::grounded_direct_v1
 * sample_id: codenet_53d3f14e9349bfac_variant_b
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
int count_dense_neighborhoods(const unsigned char *grid, int rows, int cols,
                              int begin_row, int end_row,
                              int begin_col, int end_col,
                              int min_active_neighbors) {
    int count = 0;

    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    if (begin_row < 1) begin_row = 1;
    if (begin_col < 1) begin_col = 1;
    if (end_row > rows - 2) end_row = rows - 2;
    if (end_col > cols - 2) end_col = cols - 2;
    if (begin_row > end_row || begin_col > end_col) {
        return 0;
    }

    for (int r = begin_row; r <= end_row; ++r) {
        const unsigned char *up = grid + (r - 1) * cols;
        const unsigned char *mid = grid + r * cols;
        const unsigned char *down = grid + (r + 1) * cols;

        for (int c = begin_col; c <= end_col; ++c) {
            int neighborhood_sum =
                up[c - 1] + up[c] + up[c + 1] +
                mid[c - 1] + mid[c] + mid[c + 1] +
                down[c - 1] + down[c] + down[c + 1];

            if (neighborhood_sum >= min_active_neighbors) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_dense_neighborhoods(const unsigned char *grid, int rows, int cols, int begin_row, int end_row, int begin_col, int end_col, int min_active_neighbors)
{
    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    if (begin_row < 1) begin_row = 1;
    if (begin_col < 1) begin_col = 1;
    if (end_row > rows - 2) end_row = rows - 2;
    if (end_col > cols - 2) end_col = cols - 2;
    if (begin_row > end_row || begin_col > end_col) {
        return 0;
    }

    unsigned int thresh = (min_active_neighbors <= 0) ? 0u
                           : (min_active_neighbors > 2295) ? 2296u
                           : (unsigned int)min_active_neighbors;

    int region_cols = end_col - begin_col + 1;
    size_t vlmax = __riscv_vsetvl_e8m1((size_t)region_cols);
    vuint32m4_t count_acc = __riscv_vmv_v_x_u32m4(0, vlmax);

    for (int r = begin_row; r <= end_row; ++r) {
        const unsigned char *up = grid + (r - 1) * cols;
        const unsigned char *mid = grid + r * cols;
        const unsigned char *down = grid + (r + 1) * cols;

        int c = begin_col;
        while (c <= end_col) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(end_col - c + 1));

            vuint8m1_t up_l = __riscv_vle8_v_u8m1(up + c - 1, vl);
            vuint8m1_t up_m = __riscv_vle8_v_u8m1(up + c, vl);
            vuint8m1_t up_r = __riscv_vle8_v_u8m1(up + c + 1, vl);

            vuint8m1_t md_l = __riscv_vle8_v_u8m1(mid + c - 1, vl);
            vuint8m1_t md_m = __riscv_vle8_v_u8m1(mid + c, vl);
            vuint8m1_t md_r = __riscv_vle8_v_u8m1(mid + c + 1, vl);

            vuint8m1_t dn_l = __riscv_vle8_v_u8m1(down + c - 1, vl);
            vuint8m1_t dn_m = __riscv_vle8_v_u8m1(down + c, vl);
            vuint8m1_t dn_r = __riscv_vle8_v_u8m1(down + c + 1, vl);

            vuint16m2_t up_sum = __riscv_vwaddu_vv_u16m2(up_l, up_m, vl);
            up_sum = __riscv_vwaddu_wv_u16m2(up_sum, up_r, vl);

            vuint16m2_t md_sum = __riscv_vwaddu_vv_u16m2(md_l, md_m, vl);
            md_sum = __riscv_vwaddu_wv_u16m2(md_sum, md_r, vl);

            vuint16m2_t dn_sum = __riscv_vwaddu_vv_u16m2(dn_l, dn_m, vl);
            dn_sum = __riscv_vwaddu_wv_u16m2(dn_sum, dn_r, vl);

            vuint16m2_t sum = __riscv_vadd_vv_u16m2(up_sum, md_sum, vl);
            sum = __riscv_vadd_vv_u16m2(sum, dn_sum, vl);

            vbool8_t ge = __riscv_vmsgeu_vx_u16m2_b8(sum, (uint16_t)thresh, vl);
            count_acc = __riscv_vadd_vx_u32m4_m(ge, count_acc, 1, vl);

            c += (int)vl;
        }
    }

    vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(count_acc, z, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
