/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4635
 * Dataset record id: teacher::codenet_b32fd2f445a2eb3c_variant_b::grounded_direct_v1
 * sample_id: codenet_b32fd2f445a2eb3c_variant_b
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
int tiled_neighborhood_accumulate(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w, int threshold) {
    int hits = 0;
    if (src == 0 || dst == 0 || rows <= 2 || cols <= 2 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    for (int tr = 1; tr < rows - 1; tr += tile_h) {
        int tr_end = tr + tile_h;
        if (tr_end > rows - 1) {
            tr_end = rows - 1;
        }

        for (int tc = 1; tc < cols - 1; tc += tile_w) {
            int tc_end = tc + tile_w;
            if (tc_end > cols - 1) {
                tc_end = cols - 1;
            }

            for (int r = tr; r < tr_end; ++r) {
                for (int c = tc; c < tc_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int base = (r + dr) * cols + (c - 1);
                        sum += src[base];
                        sum += src[base + 1];
                        sum += src[base + 2];
                    }
                    dst[r * cols + c] = sum;
                    if (sum >= threshold) {
                        hits++;
                    }
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighborhood_accumulate(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w, int threshold)
{
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vhit_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    if (src == 0 || dst == 0 || rows <= 2 || cols <= 2 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    for (int tr = 1; tr < rows - 1; tr += tile_h) {
        int tr_end = tr + tile_h;
        if (tr_end > rows - 1) {
            tr_end = rows - 1;
        }

        for (int tc = 1; tc < cols - 1; tc += tile_w) {
            int tc_end = tc + tile_w;
            if (tc_end > cols - 1) {
                tc_end = cols - 1;
            }

            for (int r = tr; r < tr_end; ++r) {
                int c = tc;
                while (c < tc_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(tc_end - c));

                    int top_base = (r - 1) * cols + (c - 1);
                    int mid_base = r * cols + (c - 1);
                    int bot_base = (r + 1) * cols + (c - 1);

                    vint32m1_t top_l = __riscv_vle32_v_i32m1((const int32_t *)(src + top_base), vl);
                    vint32m1_t top_m = __riscv_vle32_v_i32m1((const int32_t *)(src + top_base + 1), vl);
                    vint32m1_t top_r = __riscv_vle32_v_i32m1((const int32_t *)(src + top_base + 2), vl);
                    vint32m1_t top_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_l, top_m, vl), top_r, vl);

                    vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)(src + mid_base), vl);
                    vint32m1_t mid_m = __riscv_vle32_v_i32m1((const int32_t *)(src + mid_base + 1), vl);
                    vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)(src + mid_base + 2), vl);
                    vint32m1_t mid_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(mid_l, mid_m, vl), mid_r, vl);

                    vint32m1_t bot_l = __riscv_vle32_v_i32m1((const int32_t *)(src + bot_base), vl);
                    vint32m1_t bot_m = __riscv_vle32_v_i32m1((const int32_t *)(src + bot_base + 1), vl);
                    vint32m1_t bot_r = __riscv_vle32_v_i32m1((const int32_t *)(src + bot_base + 2), vl);
                    vint32m1_t bot_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(bot_l, bot_m, vl), bot_r, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_s, mid_s, vl), bot_s, vl);

                    int out_base = r * cols + c;
                    __riscv_vse32_v_i32m1((int32_t *)(dst + out_base), sum, vl);

                    vbool32_t m_hit = __riscv_vmsge_vx_i32m1_b32(sum, threshold, vl);
                    vint32m1_t vhit_inc = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_hit, vl);
                    vhit_acc = __riscv_vadd_vv_i32m1(vhit_acc, vhit_inc, vl);

                    c += (int)vl;
                }
            }
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vhit_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t hits_buf[1];
    __riscv_vse32_v_i32m1(hits_buf, vred, 1);
    return hits_buf[0];
}
