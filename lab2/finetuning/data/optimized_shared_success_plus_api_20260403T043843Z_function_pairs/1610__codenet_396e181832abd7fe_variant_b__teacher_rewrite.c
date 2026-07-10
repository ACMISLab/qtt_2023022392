/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1610
 * Dataset record id: teacher::codenet_396e181832abd7fe_variant_b::grounded_direct_v1
 * sample_id: codenet_396e181832abd7fe_variant_b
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
void neighborhood_block_blend(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int br = (r / 2) * 2;
            int bc = (c / 2) * 2;
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            int block_sum = 0;
            int block_count = 0;
            int rr = br;
            while (rr < r_end) {
                int cc = bc;
                while (cc < c_end) {
                    block_sum += src[rr * stride + cc];
                    block_count++;
                    cc++;
                }
                rr++;
            }

            int neigh_sum = src[r * stride + c];
            int neigh_count = 1;
            if (r > 0) {
                neigh_sum += src[(r - 1) * stride + c];
                neigh_count++;
            }
            if (r + 1 < rows) {
                neigh_sum += src[(r + 1) * stride + c];
                neigh_count++;
            }
            if (c > 0) {
                neigh_sum += src[r * stride + (c - 1)];
                neigh_count++;
            }
            if (c + 1 < cols) {
                neigh_sum += src[r * stride + (c + 1)];
                neigh_count++;
            }

            int block_avg = block_sum / block_count;
            int neigh_avg = neigh_sum / neigh_count;
            dst[r * stride + c] = (block_avg + neigh_avg) / 2;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_block_blend(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = src + r * stride;
        const int *row_up = (r > 0) ? (src + (r - 1) * stride) : (const int *)0;
        const int *row_dn = (r + 1 < rows) ? (src + (r + 1) * stride) : (const int *)0;
        int *out = dst + r * stride;

        if (cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int br = (r >> 1) << 1;
                int bc = (c >> 1) << 1;
                int r_end = br + 2;
                int c_end = bc + 2;
                if (r_end > rows) r_end = rows;
                if (c_end > cols) c_end = cols;

                int block_sum = 0;
                int block_count = 0;
                for (int rr = br; rr < r_end; ++rr) {
                    const int *prow = src + rr * stride;
                    for (int cc = bc; cc < c_end; ++cc) {
                        block_sum += prow[cc];
                        block_count++;
                    }
                }

                int neigh_sum = row[c];
                int neigh_count = 1;
                if (r > 0) {
                    neigh_sum += row_up[c];
                    neigh_count++;
                }
                if (r + 1 < rows) {
                    neigh_sum += row_dn[c];
                    neigh_count++;
                }
                if (c > 0) {
                    neigh_sum += row[c - 1];
                    neigh_count++;
                }
                if (c + 1 < cols) {
                    neigh_sum += row[c + 1];
                    neigh_count++;
                }

                int block_avg = block_sum / block_count;
                int neigh_avg = neigh_sum / neigh_count;
                out[c] = (block_avg + neigh_avg) / 2;
            }
            continue;
        }

        const int has_up = (r > 0);
        const int has_dn = (r + 1 < rows);
        const int neigh_count_row = 3 + has_up + has_dn;

        const int br = (r >> 1) << 1;
        const int *brow0 = src + br * stride;
        const int *brow1 = (br + 1 < rows) ? (src + (br + 1) * stride) : (const int *)0;
        const int block_shift = brow1 ? 2 : 1;
        const int block_bias_mask = brow1 ? 3 : 1;

        const int cols_even_end = cols & ~1;
        int c = 0;
        while (c < cols_even_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols_even_end - c));
            vl &= ~(size_t)1;
            if (vl == 0) {
                break;
            }

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v_parity = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t mask_even = __riscv_vmseq_vx_u32m1_b32(v_parity, 0u, vl);

            vint32m1_t v_b0 = __riscv_vle32_v_i32m1(brow0 + c, vl);
            vint32m1_t v_b0_prev = __riscv_vslide1up_vx_i32m1(v_b0, 0, vl);
            vint32m1_t v_b0_next = __riscv_vslide1down_vx_i32m1(v_b0, 0, vl);
            vint32m1_t v_b0_partner = __riscv_vmerge_vvm_i32m1(v_b0_prev, v_b0_next, mask_even, vl);
            vint32m1_t v_pair_sum0 = __riscv_vadd_vv_i32m1(v_b0, v_b0_partner, vl);

            vint32m1_t v_block_sum = v_pair_sum0;
            if (brow1) {
                vint32m1_t v_b1 = __riscv_vle32_v_i32m1(brow1 + c, vl);
                vint32m1_t v_b1_prev = __riscv_vslide1up_vx_i32m1(v_b1, 0, vl);
                vint32m1_t v_b1_next = __riscv_vslide1down_vx_i32m1(v_b1, 0, vl);
                vint32m1_t v_b1_partner = __riscv_vmerge_vvm_i32m1(v_b1_prev, v_b1_next, mask_even, vl);
                vint32m1_t v_pair_sum1 = __riscv_vadd_vv_i32m1(v_b1, v_b1_partner, vl);
                v_block_sum = __riscv_vadd_vv_i32m1(v_block_sum, v_pair_sum1, vl);
            }

            vint32m1_t v_block_sign = __riscv_vsra_vx_i32m1(v_block_sum, 31, vl);
            vint32m1_t v_block_bias = __riscv_vand_vx_i32m1(v_block_sign, block_bias_mask, vl);
            vint32m1_t v_block_avg =
                __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(v_block_sum, v_block_bias, vl), block_shift, vl);

            vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);
            int scalar_left = (c > 0) ? row[c - 1] : 0;
            int c_next = c + (int)vl;
            int scalar_right = (c_next < cols) ? row[c_next] : 0;
            vint32m1_t v_left = __riscv_vslide1up_vx_i32m1(v_center, scalar_left, vl);
            vint32m1_t v_right = __riscv_vslide1down_vx_i32m1(v_center, scalar_right, vl);

            vint32m1_t v_neigh_sum = __riscv_vadd_vv_i32m1(v_center, v_left, vl);
            v_neigh_sum = __riscv_vadd_vv_i32m1(v_neigh_sum, v_right, vl);
            if (has_up) {
                vint32m1_t v_up = __riscv_vle32_v_i32m1(row_up + c, vl);
                v_neigh_sum = __riscv_vadd_vv_i32m1(v_neigh_sum, v_up, vl);
            }
            if (has_dn) {
                vint32m1_t v_dn = __riscv_vle32_v_i32m1(row_dn + c, vl);
                v_neigh_sum = __riscv_vadd_vv_i32m1(v_neigh_sum, v_dn, vl);
            }

            vint32m1_t v_neigh_avg;
            if (neigh_count_row == 4) {
                vint32m1_t v_ns_sign = __riscv_vsra_vx_i32m1(v_neigh_sum, 31, vl);
                vint32m1_t v_ns_bias = __riscv_vand_vx_i32m1(v_ns_sign, 3, vl);
                v_neigh_avg =
                    __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(v_neigh_sum, v_ns_bias, vl), 2, vl);
            } else {
                v_neigh_avg = __riscv_vdiv_vx_i32m1(v_neigh_sum, neigh_count_row, vl);
            }

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_block_avg, v_neigh_avg, vl);
            vint32m1_t v_sum_sign = __riscv_vsra_vx_i32m1(v_sum, 31, vl);
            vint32m1_t v_sum_bias = __riscv_vand_vx_i32m1(v_sum_sign, 1, vl);
            vint32m1_t v_out =
                __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(v_sum, v_sum_bias, vl), 1, vl);
            __riscv_vse32_v_i32m1(out + c, v_out, vl);

            c = c_next;
        }

        for (int edge = 0; edge < 2; ++edge) {
            int ec = (edge == 0) ? 0 : (cols - 1);

            int bc = (ec >> 1) << 1;
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int block_sum = 0;
            int block_count = 0;
            for (int rr = br; rr < r_end; ++rr) {
                const int *prow = src + rr * stride;
                for (int cc = bc; cc < c_end; ++cc) {
                    block_sum += prow[cc];
                    block_count++;
                }
            }

            int neigh_sum = row[ec];
            int neigh_count = 1;
            if (has_up) {
                neigh_sum += row_up[ec];
                neigh_count++;
            }
            if (has_dn) {
                neigh_sum += row_dn[ec];
                neigh_count++;
            }
            if (ec > 0) {
                neigh_sum += row[ec - 1];
                neigh_count++;
            }
            if (ec + 1 < cols) {
                neigh_sum += row[ec + 1];
                neigh_count++;
            }

            int block_avg = block_sum / block_count;
            int neigh_avg = neigh_sum / neigh_count;
            out[ec] = (block_avg + neigh_avg) / 2;
        }
    }
}
