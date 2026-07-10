/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5539
 * Dataset record id: teacher::codenet_dc6b8ecb7a2eba54_variant_b::grounded_direct_v1
 * sample_id: codenet_dc6b8ecb7a2eba54_variant_b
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
long long accumulate_block_neighbor_quadratic(const int *grid, int rows, int cols, int stride, int block, int step) {
    if (!grid || rows <= 0 || cols <= 0 || stride < cols || block <= 0 || step <= 0) {
        return 0;
    }

    long long total = 0;

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; r += step) {
                for (int c = bc; c < c_end; c += step) {
                    int neighborhood_sum = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const int *row_ptr = grid + rr * stride;

                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            neighborhood_sum += row_ptr[cc];
                        }
                    }

                    int center = grid[r * stride + c];
                    total += (long long)center * center * neighborhood_sum * step;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_block_neighbor_quadratic(const int *grid, int rows, int cols, int stride, int block, int step)
{
    if (!grid || rows <= 0 || cols <= 0 || stride < cols || block <= 0 || step <= 0) {
        return 0;
    }

    long long total = 0;
    const int64_t step64 = (int64_t)step;

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            int width = c_end - bc;
            if (width <= 0) {
                continue;
            }

            int sample_count = (width + step - 1) / step;
            int seg_len = width + 2;
            int64_t row_up[seg_len];
            int64_t row_mid[seg_len];
            int64_t row_dn[seg_len];
            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int64_t);

            for (int r = br; r < r_end; r += step) {
                int has_up = (r > 0);
                int has_dn = (r + 1 < rows);
                int row_base = r * stride;
                int up_base = (r - 1) * stride;
                int dn_base = (r + 1) * stride;

                for (int i = 0; i < seg_len; ++i) {
                    int cc = bc + i - 1;
                    int64_t up_v = 0;
                    int64_t mid_v = 0;
                    int64_t dn_v = 0;

                    if (cc >= 0 && cc < cols) {
                        mid_v = (int64_t)grid[row_base + cc];
                        if (has_up) {
                            up_v = (int64_t)grid[up_base + cc];
                        }
                        if (has_dn) {
                            dn_v = (int64_t)grid[dn_base + cc];
                        }
                    }

                    row_up[i] = up_v;
                    row_mid[i] = mid_v;
                    row_dn[i] = dn_v;
                }

                size_t vl = __riscv_vsetvl_e64m1((size_t)sample_count);
                vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);

                int processed = 0;
                for (; processed + (int)vl <= sample_count; processed += (int)vl) {
                    size_t lane_offset = (size_t)processed * (size_t)step;

                    vint64m1_t sum_vec = __riscv_vmv_v_x_i64m1(0, vl);

                    vint64m1_t up_l = __riscv_vlse64_v_i64m1(row_up + lane_offset, byte_stride, vl);
                    vint64m1_t up_c = __riscv_vlse64_v_i64m1(row_up + lane_offset + 1, byte_stride, vl);
                    vint64m1_t up_r = __riscv_vlse64_v_i64m1(row_up + lane_offset + 2, byte_stride, vl);
                    vint64m1_t up_sum = __riscv_vadd_vv_i64m1(up_l, up_c, vl);
                    up_sum = __riscv_vadd_vv_i64m1(up_sum, up_r, vl);
                    sum_vec = __riscv_vadd_vv_i64m1(sum_vec, up_sum, vl);

                    vint64m1_t mid_l = __riscv_vlse64_v_i64m1(row_mid + lane_offset, byte_stride, vl);
                    vint64m1_t mid_c = __riscv_vlse64_v_i64m1(row_mid + lane_offset + 1, byte_stride, vl);
                    vint64m1_t mid_r = __riscv_vlse64_v_i64m1(row_mid + lane_offset + 2, byte_stride, vl);
                    vint64m1_t mid_sum = __riscv_vadd_vv_i64m1(mid_l, mid_c, vl);
                    mid_sum = __riscv_vadd_vv_i64m1(mid_sum, mid_r, vl);
                    sum_vec = __riscv_vadd_vv_i64m1(sum_vec, mid_sum, vl);

                    vint64m1_t dn_l = __riscv_vlse64_v_i64m1(row_dn + lane_offset, byte_stride, vl);
                    vint64m1_t dn_c = __riscv_vlse64_v_i64m1(row_dn + lane_offset + 1, byte_stride, vl);
                    vint64m1_t dn_r = __riscv_vlse64_v_i64m1(row_dn + lane_offset + 2, byte_stride, vl);
                    vint64m1_t dn_sum = __riscv_vadd_vv_i64m1(dn_l, dn_c, vl);
                    dn_sum = __riscv_vadd_vv_i64m1(dn_sum, dn_r, vl);
                    sum_vec = __riscv_vadd_vv_i64m1(sum_vec, dn_sum, vl);

                    vint64m1_t center_vec = __riscv_vlse64_v_i64m1(row_mid + lane_offset + 1, byte_stride, vl);
                    vint64m1_t center_sq = __riscv_vmul_vv_i64m1(center_vec, center_vec, vl);
                    vint64m1_t prod = __riscv_vmul_vv_i64m1(center_sq, sum_vec, vl);
                    prod = __riscv_vmul_vx_i64m1(prod, step64, vl);
                    vacc = __riscv_vadd_vv_i64m1(vacc, prod, vl);
                }

                int rem = sample_count - processed;
                if (rem > 0) {
                    size_t lane_offset = (size_t)processed * (size_t)step;
                    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
                    vbool64_t mask = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)rem, vl);
                    vbool64_t mask_inv = __riscv_vmnot_m_b64(mask, vl);
                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);

                    vint64m1_t sum_vec = vzero;

                    vint64m1_t up_l = __riscv_vlse64_v_i64m1_m(mask, row_up + lane_offset, byte_stride, vl);
                    up_l = __riscv_vmerge_vxm_i64m1(up_l, 0, mask_inv, vl);
                    vint64m1_t up_c = __riscv_vlse64_v_i64m1_m(mask, row_up + lane_offset + 1, byte_stride, vl);
                    up_c = __riscv_vmerge_vxm_i64m1(up_c, 0, mask_inv, vl);
                    vint64m1_t up_r = __riscv_vlse64_v_i64m1_m(mask, row_up + lane_offset + 2, byte_stride, vl);
                    up_r = __riscv_vmerge_vxm_i64m1(up_r, 0, mask_inv, vl);
                    vint64m1_t up_sum = __riscv_vadd_vv_i64m1(up_l, up_c, vl);
                    up_sum = __riscv_vadd_vv_i64m1(up_sum, up_r, vl);
                    sum_vec = __riscv_vadd_vv_i64m1(sum_vec, up_sum, vl);

                    vint64m1_t mid_l = __riscv_vlse64_v_i64m1_m(mask, row_mid + lane_offset, byte_stride, vl);
                    mid_l = __riscv_vmerge_vxm_i64m1(mid_l, 0, mask_inv, vl);
                    vint64m1_t mid_c = __riscv_vlse64_v_i64m1_m(mask, row_mid + lane_offset + 1, byte_stride, vl);
                    mid_c = __riscv_vmerge_vxm_i64m1(mid_c, 0, mask_inv, vl);
                    vint64m1_t mid_r = __riscv_vlse64_v_i64m1_m(mask, row_mid + lane_offset + 2, byte_stride, vl);
                    mid_r = __riscv_vmerge_vxm_i64m1(mid_r, 0, mask_inv, vl);
                    vint64m1_t mid_sum = __riscv_vadd_vv_i64m1(mid_l, mid_c, vl);
                    mid_sum = __riscv_vadd_vv_i64m1(mid_sum, mid_r, vl);
                    sum_vec = __riscv_vadd_vv_i64m1(sum_vec, mid_sum, vl);

                    vint64m1_t dn_l = __riscv_vlse64_v_i64m1_m(mask, row_dn + lane_offset, byte_stride, vl);
                    dn_l = __riscv_vmerge_vxm_i64m1(dn_l, 0, mask_inv, vl);
                    vint64m1_t dn_c = __riscv_vlse64_v_i64m1_m(mask, row_dn + lane_offset + 1, byte_stride, vl);
                    dn_c = __riscv_vmerge_vxm_i64m1(dn_c, 0, mask_inv, vl);
                    vint64m1_t dn_r = __riscv_vlse64_v_i64m1_m(mask, row_dn + lane_offset + 2, byte_stride, vl);
                    dn_r = __riscv_vmerge_vxm_i64m1(dn_r, 0, mask_inv, vl);
                    vint64m1_t dn_sum = __riscv_vadd_vv_i64m1(dn_l, dn_c, vl);
                    dn_sum = __riscv_vadd_vv_i64m1(dn_sum, dn_r, vl);
                    sum_vec = __riscv_vadd_vv_i64m1(sum_vec, dn_sum, vl);

                    vint64m1_t center_vec = __riscv_vlse64_v_i64m1_m(mask, row_mid + lane_offset + 1, byte_stride, vl);
                    center_vec = __riscv_vmerge_vxm_i64m1(center_vec, 0, mask_inv, vl);
                    vint64m1_t center_sq = __riscv_vmul_vv_i64m1(center_vec, center_vec, vl);
                    vint64m1_t prod = __riscv_vmul_vv_i64m1(center_sq, sum_vec, vl);
                    prod = __riscv_vmul_vx_i64m1(prod, step64, vl);
                    vacc = __riscv_vadd_vv_i64m1(vacc, prod, vl);
                }

                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vl);
                int64_t row_total = 0;
                __riscv_vse64_v_i64m1(&row_total, vsum, (size_t)1);
                total += (long long)row_total;
            }
        }
    }

    return total;
}
