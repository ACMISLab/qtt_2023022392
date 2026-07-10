/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1595
 * Dataset record id: teacher::codenet_38e498b9bb84a8b6_variant_b::grounded_direct_v1
 * sample_id: codenet_38e498b9bb84a8b6_variant_b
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
int extract_block_chain_scores(const int *matrix, int rows, int cols, int block_h, int block_w, int *scores) {
    if (!matrix || !scores || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int blocks_r = rows / block_h;
    int blocks_c = cols / block_w;
    if (blocks_r <= 0 || blocks_c <= 0) {
        return 0;
    }

    int total_score = 0;
    int block_area = block_h * block_w;

    for (int br = 0; br < blocks_r; ++br) {
        for (int bc = 0; bc < blocks_c; ++bc) {
            int base_r = br * block_h;
            int base_c = bc * block_w;
            int best_sum = 0;
            int found = 0;

            for (int p0 = 0; p0 < block_area; ++p0) {
                int r0 = base_r + p0 / block_w;
                int c0 = base_c + p0 % block_w;
                int v0 = matrix[r0 * cols + c0];

                for (int p1 = p0 + 1; p1 < block_area; ++p1) {
                    int r1 = base_r + p1 / block_w;
                    int c1 = base_c + p1 % block_w;
                    int v1 = matrix[r1 * cols + c1];
                    if (v1 <= v0) {
                        continue;
                    }

                    for (int p2 = p1 + 1; p2 < block_area; ++p2) {
                        int r2 = base_r + p2 / block_w;
                        int c2 = base_c + p2 % block_w;
                        int v2 = matrix[r2 * cols + c2];
                        if (v2 <= v1) {
                            continue;
                        }

                        for (int p3 = p2 + 1; p3 < block_area; ++p3) {
                            int r3 = base_r + p3 / block_w;
                            int c3 = base_c + p3 % block_w;
                            int v3 = matrix[r3 * cols + c3];
                            if (v3 <= v2) {
                                continue;
                            }

                            int chain_sum = v0 + v1 + v2 + v3;
                            if (!found || chain_sum > best_sum) {
                                best_sum = chain_sum;
                                found = 1;
                            }
                        }
                    }
                }
            }

            int out_idx = br * blocks_c + bc;
            scores[out_idx] = found ? best_sum : 0;
            total_score += scores[out_idx];
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_block_chain_scores(const int *matrix, int rows, int cols, int block_h, int block_w, int *scores)
{
    if (!matrix || !scores || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int blocks_r = rows / block_h;
    int blocks_c = cols / block_w;
    if (blocks_r <= 0 || blocks_c <= 0) {
        return 0;
    }

    int total_score = 0;
    int block_area = block_h * block_w;
    const int32_t neg_inf = (int32_t)(-2147483647 - 1);

    int32_t vals[block_area];
    int32_t dp2[block_area];
    int32_t dp3[block_area];

    for (int br = 0; br < blocks_r; ++br) {
        for (int bc = 0; bc < blocks_c; ++bc) {
            int base_r = br * block_h;
            int base_c = bc * block_w;

            for (int rr = 0; rr < block_h; ++rr) {
                const int32_t *row = (const int32_t *)(matrix + (base_r + rr) * cols + base_c);
                int off = rr * block_w;
                for (int cc = 0; cc < block_w; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - cc));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row + cc, vl);
                    __riscv_vse32_v_i32m1(vals + off + cc, v, vl);
                    cc += (int)vl;
                }
            }

            {
                int i = 0;
                while (i < block_area) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_area - i));
                    vint32m1_t fill = __riscv_vmv_v_x_i32m1(neg_inf, vl);
                    __riscv_vse32_v_i32m1(dp2 + i, fill, vl);
                    __riscv_vse32_v_i32m1(dp3 + i, fill, vl);
                    i += (int)vl;
                }
            }

            int best_sum = 0;
            int found = 0;

            for (int p = 0; p < block_area; ++p) {
                int32_t ap = vals[p];
                if (p == 0) {
                    continue;
                }

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)p);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

                vint32m1_t vmax_a = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);
                vint32m1_t vmax_dp2 = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);
                vint32m1_t vmax_dp3 = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);

                for (int q = 0; q < p; q += (int)vlmax) {
                    size_t remaining = (size_t)p - (size_t)q;
                    vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                    vint32m1_t va = __riscv_vle32_v_i32m1_m(active, vals + q, vlmax);
                    vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(va, ap, vlmax);
                    vbool32_t m_a = __riscv_vmand_mm_b32(mlt, active, vlmax);
                    vmax_a = __riscv_vmax_vv_i32m1_m(m_a, vmax_a, va, vlmax);

                    vint32m1_t v2 = __riscv_vle32_v_i32m1_m(active, dp2 + q, vlmax);
                    vbool32_t m2valid = __riscv_vmsne_vx_i32m1_b32(v2, neg_inf, vlmax);
                    vbool32_t m2 = __riscv_vmand_mm_b32(m_a, m2valid, vlmax);
                    vmax_dp2 = __riscv_vmax_vv_i32m1_m(m2, vmax_dp2, v2, vlmax);

                    vint32m1_t v3 = __riscv_vle32_v_i32m1_m(active, dp3 + q, vlmax);
                    vbool32_t m3valid = __riscv_vmsne_vx_i32m1_b32(v3, neg_inf, vlmax);
                    vbool32_t m3 = __riscv_vmand_mm_b32(m_a, m3valid, vlmax);
                    vmax_dp3 = __riscv_vmax_vv_i32m1_m(m3, vmax_dp3, v3, vlmax);
                }

                vint32m1_t vneg = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);
                int32_t max_a = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmax_a, vneg, vlmax));
                int32_t max2 = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmax_dp2, vneg, vlmax));
                int32_t max3 = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmax_dp3, vneg, vlmax));

                if (max_a != neg_inf) {
                    dp2[p] = max_a + ap;
                }
                if (max2 != neg_inf) {
                    dp3[p] = max2 + ap;
                }
                if (max3 != neg_inf) {
                    int32_t d4 = max3 + ap;
                    if (!found || d4 > best_sum) {
                        best_sum = d4;
                        found = 1;
                    }
                }
            }

            int out_idx = br * blocks_c + bc;
            scores[out_idx] = found ? best_sum : 0;
            total_score += scores[out_idx];
        }
    }

    return total_score;
}
