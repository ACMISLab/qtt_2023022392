/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6209
 * Dataset record id: teacher::codenet_ab390e5b5fa60fbc_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ab390e5b5fa60fbc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void collapse_unmarked_down(int *stage, const int *marked, int H, int W) {
    for (int x = 0; x < W; ++x) {
        int pos = H - 1;
        for (int y = H - 1; y >= 0; --y) {
            int idx = y * W + x;
            if (!marked[idx]) {
                stage[pos * W + x] = stage[idx];
                --pos;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void collapse_unmarked_down(int *stage, const int *marked, int H, int W)
{
    if (H <= 0 || W <= 0) {
        return;
    }

    int pos[W];
    for (int x = 0; x < W; ++x) {
        pos[x] = H - 1;
    }

    for (int y = H - 1; y >= 0; --y) {
        const int *marked_row = marked + (size_t)y * (size_t)W;
        const int *stage_row = stage + (size_t)y * (size_t)W;

        for (int x = 0; x < W; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - x));

            vint32m1_t v_mark = __riscv_vle32_v_i32m1((const int32_t *)(marked_row + x), vl);
            vbool32_t m_unmarked = __riscv_vmseq_vx_i32m1_b32(v_mark, 0, vl);

            vint32m1_t v_val = __riscv_vle32_v_i32m1((const int32_t *)(stage_row + x), vl);
            vint32m1_t v_pos = __riscv_vle32_v_i32m1((const int32_t *)(pos + x), vl);

            vuint32m1_t v_lane = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v_x = __riscv_vadd_vx_u32m1(v_lane, (uint32_t)x, vl);
            vuint32m1_t v_pos_u = __riscv_vreinterpret_v_i32m1_u32m1(v_pos);
            vuint32m1_t v_idx = __riscv_vadd_vv_u32m1(__riscv_vmul_vx_u32m1(v_pos_u, (uint32_t)W, vl), v_x, vl);
            vuint32m1_t v_off = __riscv_vsll_vx_u32m1(v_idx, 2, vl);

            __riscv_vsuxei32_v_i32m1_m(m_unmarked, (int32_t *)stage, v_off, v_val, vl);

            v_pos = __riscv_vsub_vx_i32m1_m(m_unmarked, v_pos, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(pos + x), v_pos, vl);

            x += (int)vl;
        }
    }
}
