/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2082
 * Dataset record id: teacher::codenet_4b06d5f2b2542693_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b06d5f2b2542693_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void update_next_stone_row(int H, int W, const unsigned char *restrict to_disappear, int *restrict next_stone_row) {
    for (int i = H - 1; i >= 0; --i) {
        int row_base = i * W;
        int below_base = (i + 1) * W;
        for (int j = 0; j < W; ++j) {
            int idx = row_base + j;
            int v = (i == H - 1) ? (H - 1) : (next_stone_row[below_base + j] - 1);
            v = (v > -1) ? v : -1;
            while (v != -1 && to_disappear[v * W + j] != 0) {
                --v;
            }
            next_stone_row[idx] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_next_stone_row(int H, int W, const unsigned char *restrict to_disappear, int *restrict next_stone_row)
{
    const uint8_t *td = (const uint8_t *)to_disappear;

    for (int i = H - 1; i >= 0; --i) {
        if (W <= 0) {
            continue;
        }

        int *row_ptr = next_stone_row + i * W;
        const int *below_ptr = next_stone_row + (i + 1) * W;

        for (int j = 0; j < W; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - j));

            vint32m1_t v;
            if (i == H - 1) {
                v = __riscv_vmv_v_x_i32m1((int32_t)(H - 1), vl);
            } else {
                vint32m1_t below_v = __riscv_vle32_v_i32m1((const int32_t *)(below_ptr + j), vl);
                v = __riscv_vadd_vx_i32m1(below_v, (int32_t)-1, vl);
            }

            v = __riscv_vmax_vx_i32m1(v, (int32_t)-1, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vint32m1_t vcol = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), (int32_t)j, vl);

            while (1) {
                const vbool32_t m_active = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
                if (__riscv_vfirst_m_b32(m_active, vl) < 0) {
                    break;
                }

                const vint32m1_t v_safe = __riscv_vmax_vx_i32m1(v, 0, vl);
                const vint32m1_t vidx_i32 = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(v_safe, (int32_t)W, vl), vcol, vl);
                const vuint32m1_t vidx_u32 = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i32);

                const size_t vl8 = __riscv_vsetvl_e8mf4(vl);
                const vuint8mf4_t vdis = __riscv_vluxei32_v_u8mf4(td, vidx_u32, vl8);
                const vbool32_t m_dis = __riscv_vmsne_vx_u8mf4_b32(vdis, 0, vl8);

                vl = __riscv_vsetvl_e32m1(vl);
                const vbool32_t m_dec = __riscv_vmand_mm_b32(m_active, m_dis, vl);
                if (__riscv_vfirst_m_b32(m_dec, vl) < 0) {
                    break;
                }

                const vint32m1_t v_dec = __riscv_vadd_vx_i32m1(v, (int32_t)-1, vl);
                v = __riscv_vmerge_vvm_i32m1(v, v_dec, m_dec, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(row_ptr + j), v, vl);
            j += (int)vl;
        }
    }
}
