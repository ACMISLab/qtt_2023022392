/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6506
 * Dataset record id: teacher::codenet_1ab065aa2d0958d6_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1ab065aa2d0958d6_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int propagate_region_levels(const unsigned char *map, int h, int w, unsigned char target, int max_rounds, int stride, int *level)
{
    if (!map || !level || h <= 0 || w <= 0 || max_rounds <= 0) {
        return 0;
    }

    int n = h * w;
    if (stride <= 0) {
        stride = 1;
    }
    if (stride > n) {
        stride = n;
    }

    int total_changes = 0;

    for (int round = 0; round < max_rounds; ++round) {
        int round_changes = 0;

        for (int lane = 0; lane < stride; ++lane) {
            for (int idx = lane; idx < n; idx += stride) {
                if (map[idx] != target) {
                    continue;
                }

                int row = idx / w;
                int col = idx - row * w;
                int best = level[idx];

                if (row > 0) {
                    int up = idx - w;
                    if (map[up] == target && level[up] + 1 > best) {
                        best = level[up] + 1;
                    }
                }
                if (row + 1 < h) {
                    int down = idx + w;
                    if (map[down] == target && level[down] + 1 > best) {
                        best = level[down] + 1;
                    }
                }
                if (col > 0) {
                    int left = idx - 1;
                    if (map[left] == target && level[left] + 1 > best) {
                        best = level[left] + 1;
                    }
                }
                if (col + 1 < w) {
                    int right = idx + 1;
                    if (map[right] == target && level[right] + 1 > best) {
                        best = level[right] + 1;
                    }
                }

                if (best != level[idx]) {
                    level[idx] = best;
                    ++round_changes;
                }
            }
        }

        total_changes += round_changes;
        if (round_changes == 0) {
            break;
        }
    }

    return total_changes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_region_levels(const unsigned char *map, int h, int w, unsigned char target, int max_rounds, int stride, int *level)
{
    if (!map || !level || h <= 0 || w <= 0 || max_rounds <= 0) {
        return 0;
    }

    int n = h * w;
    if (stride <= 0) {
        stride = 1;
    }
    if (stride > n) {
        stride = n;
    }

    int total_changes = 0;
    const int can_vectorize = (stride > 1) && ((w % stride) != 0);

    if (!can_vectorize) {
        for (int round = 0; round < max_rounds; ++round) {
            int round_changes = 0;

            for (int lane = 0; lane < stride; ++lane) {
                for (int idx = lane; idx < n; idx += stride) {
                    if (map[idx] != target) {
                        continue;
                    }

                    int row = idx / w;
                    int col = idx - row * w;
                    int best = level[idx];

                    if (row > 0) {
                        int up = idx - w;
                        if (map[up] == target && level[up] + 1 > best) {
                            best = level[up] + 1;
                        }
                    }
                    if (row + 1 < h) {
                        int down = idx + w;
                        if (map[down] == target && level[down] + 1 > best) {
                            best = level[down] + 1;
                        }
                    }
                    if (col > 0) {
                        int left = idx - 1;
                        if (map[left] == target && level[left] + 1 > best) {
                            best = level[left] + 1;
                        }
                    }
                    if (col + 1 < w) {
                        int right = idx + 1;
                        if (map[right] == target && level[right] + 1 > best) {
                            best = level[right] + 1;
                        }
                    }

                    if (best != level[idx]) {
                        level[idx] = best;
                        ++round_changes;
                    }
                }
            }

            total_changes += round_changes;
            if (round_changes == 0) {
                break;
            }
        }

        return total_changes;
    }

    for (int round = 0; round < max_rounds; ++round) {
        int round_changes = 0;

        for (int lane = 0; lane < stride; ++lane) {
            int count = (n - lane + stride - 1) / stride;
            const uint32_t stride_u = (uint32_t)stride;
            const uint32_t lane_u = (uint32_t)lane;
            const uint32_t w_u = (uint32_t)w;
            const uint32_t n_u = (uint32_t)n;
            const uint32_t w_m1_u = (uint32_t)(w - 1);

            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
                vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vk, stride_u, vl);
                vidx = __riscv_vadd_vx_u32m1(vidx, lane_u, vl);

                vuint32m1_t voff = __riscv_vmul_vx_u32m1(vidx, 4u, vl);

                vuint32m1_t vcol = __riscv_vremu_vx_u32m1(vidx, w_u, vl);
                vbool32_t m_left = __riscv_vmsne_vx_u32m1_b32(vcol, 0u, vl);
                vbool32_t m_right = __riscv_vmsne_vx_u32m1_b32(vcol, w_m1_u, vl);

                vbool32_t m_up = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vidx, w_u, vl), vl);
                vuint32m1_t vidx_down = __riscv_vadd_vx_u32m1(vidx, w_u, vl);
                vbool32_t m_down = __riscv_vmsltu_vx_u32m1_b32(vidx_down, n_u, vl);

                vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, vl);

                vuint32m1_t idx_up = __riscv_vsub_vx_u32m1(vidx, w_u, vl);
                vuint32m1_t idx_up_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx_up, m_up, vl);
                vuint32m1_t idx_down_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, vidx_down, m_down, vl);

                vuint32m1_t idx_left = __riscv_vsub_vx_u32m1(vidx, 1u, vl);
                vuint32m1_t idx_left_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx_left, m_left, vl);
                vuint32m1_t idx_right = __riscv_vadd_vx_u32m1(vidx, 1u, vl);
                vuint32m1_t idx_right_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx_right, m_right, vl);

                __riscv_vsetvl_e8mf4(vl);
                vuint8mf4_t map_cur = __riscv_vluxei32_v_u8mf4((const uint8_t *)map, vidx, vl);
                vuint8mf4_t map_up = __riscv_vluxei32_v_u8mf4((const uint8_t *)map, idx_up_safe, vl);
                vuint8mf4_t map_down = __riscv_vluxei32_v_u8mf4((const uint8_t *)map, idx_down_safe, vl);
                vuint8mf4_t map_left = __riscv_vluxei32_v_u8mf4((const uint8_t *)map, idx_left_safe, vl);
                vuint8mf4_t map_right = __riscv_vluxei32_v_u8mf4((const uint8_t *)map, idx_right_safe, vl);

                vbool32_t m_cell = __riscv_vmseq_vx_u8mf4_b32(map_cur, (uint8_t)target, vl);
                vbool32_t m_map_up = __riscv_vmseq_vx_u8mf4_b32(map_up, (uint8_t)target, vl);
                vbool32_t m_map_down = __riscv_vmseq_vx_u8mf4_b32(map_down, (uint8_t)target, vl);
                vbool32_t m_map_left = __riscv_vmseq_vx_u8mf4_b32(map_left, (uint8_t)target, vl);
                vbool32_t m_map_right = __riscv_vmseq_vx_u8mf4_b32(map_right, (uint8_t)target, vl);

                __riscv_vsetvl_e32m1(vl);

                vint32m1_t vcur = __riscv_vluxei32_v_i32m1((const int32_t *)level, voff, vl);
                vint32m1_t vbest = vcur;

                vuint32m1_t off_up = __riscv_vmul_vx_u32m1(idx_up_safe, 4u, vl);
                vuint32m1_t off_down = __riscv_vmul_vx_u32m1(idx_down_safe, 4u, vl);
                vuint32m1_t off_left = __riscv_vmul_vx_u32m1(idx_left_safe, 4u, vl);
                vuint32m1_t off_right = __riscv_vmul_vx_u32m1(idx_right_safe, 4u, vl);

                vint32m1_t lvl_up = __riscv_vluxei32_v_i32m1((const int32_t *)level, off_up, vl);
                vint32m1_t lvl_down = __riscv_vluxei32_v_i32m1((const int32_t *)level, off_down, vl);
                vint32m1_t lvl_left = __riscv_vluxei32_v_i32m1((const int32_t *)level, off_left, vl);
                vint32m1_t lvl_right = __riscv_vluxei32_v_i32m1((const int32_t *)level, off_right, vl);

                vint32m1_t cand_up = __riscv_vadd_vx_i32m1(lvl_up, 1, vl);
                vint32m1_t cand_down = __riscv_vadd_vx_i32m1(lvl_down, 1, vl);
                vint32m1_t cand_left = __riscv_vadd_vx_i32m1(lvl_left, 1, vl);
                vint32m1_t cand_right = __riscv_vadd_vx_i32m1(lvl_right, 1, vl);

                vbool32_t m_cons_up = __riscv_vmand_mm_b32(m_cell, m_up, vl);
                m_cons_up = __riscv_vmand_mm_b32(m_cons_up, m_map_up, vl);
                vint32m1_t vmax_up = __riscv_vmax_vv_i32m1(vbest, cand_up, vl);
                vbest = __riscv_vmerge_vvm_i32m1(vbest, vmax_up, m_cons_up, vl);

                vbool32_t m_cons_down = __riscv_vmand_mm_b32(m_cell, m_down, vl);
                m_cons_down = __riscv_vmand_mm_b32(m_cons_down, m_map_down, vl);
                vint32m1_t vmax_down = __riscv_vmax_vv_i32m1(vbest, cand_down, vl);
                vbest = __riscv_vmerge_vvm_i32m1(vbest, vmax_down, m_cons_down, vl);

                vbool32_t m_cons_left = __riscv_vmand_mm_b32(m_cell, m_left, vl);
                m_cons_left = __riscv_vmand_mm_b32(m_cons_left, m_map_left, vl);
                vint32m1_t vmax_left = __riscv_vmax_vv_i32m1(vbest, cand_left, vl);
                vbest = __riscv_vmerge_vvm_i32m1(vbest, vmax_left, m_cons_left, vl);

                vbool32_t m_cons_right = __riscv_vmand_mm_b32(m_cell, m_right, vl);
                m_cons_right = __riscv_vmand_mm_b32(m_cons_right, m_map_right, vl);
                vint32m1_t vmax_right = __riscv_vmax_vv_i32m1(vbest, cand_right, vl);
                vbest = __riscv_vmerge_vvm_i32m1(vbest, vmax_right, m_cons_right, vl);

                vbool32_t m_change = __riscv_vmsne_vv_i32m1_b32(vbest, vcur, vl);
                m_change = __riscv_vmand_mm_b32(m_change, m_cell, vl);

                __riscv_vsuxei32_v_i32m1_m(m_change, (int32_t *)level, voff, vbest, vl);
                round_changes += (int)__riscv_vcpop_m_b32(m_change, vl);

                k += (int)vl;
            }
        }

        total_changes += round_changes;
        if (round_changes == 0) {
            break;
        }
    }

    return total_changes;
}
