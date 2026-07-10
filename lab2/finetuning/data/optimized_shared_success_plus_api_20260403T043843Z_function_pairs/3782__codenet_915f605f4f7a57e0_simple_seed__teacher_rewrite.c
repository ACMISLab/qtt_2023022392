/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3782
 * Dataset record id: teacher::codenet_915f605f4f7a57e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_915f605f4f7a57e0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void move_up_simple(int y, int w, int *restrict ts) {
    if (y > 0) {
        for (int x = 0; x < w; ++x) {
            int idx_y = y * w + x;
            int idx_up = (y - 1) * w + x;
            if (ts[idx_y] && !ts[idx_up]) {
                int y2 = y - 1;
                for (; y2 - 1 >= 0 && !ts[(y2 - 1) * w + x]; --y2) {
                }
                int idx_y2 = y2 * w + x;
                int tmp = ts[idx_y];
                ts[idx_y] = ts[idx_y2];
                ts[idx_y2] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_up_simple(int y, int w, int *restrict ts)
{
    if (y <= 0 || w <= 0) {
        return;
    }

    int row_y = y * w;
    int row_up = (y - 1) * w;

    int x = 0;
    while (x < w) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(w - x));
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(ts + row_y + x), vl);
        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(ts + row_up + x), vl);

        vbool32_t y_nz = __riscv_vmsne_vx_i32m1_b32(vy, 0, vl);
        vbool32_t up_z = __riscv_vmseq_vx_i32m1_b32(vup, 0, vl);
        vbool32_t todo = __riscv_vmand_mm_b32(y_nz, up_z, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        long lane = __riscv_vfirst_m_b32(todo, vl);
        while (lane >= 0) {
            int col = x + (int)lane;
            int y2 = y - 1;
            while (y2 - 1 >= 0 && ts[(y2 - 1) * w + col] == 0) {
                --y2;
            }
            int idx_y = row_y + col;
            int idx_y2 = y2 * w + col;
            int tmp = ts[idx_y];
            ts[idx_y] = ts[idx_y2];
            ts[idx_y2] = tmp;

            vbool32_t is_lane = __riscv_vmseq_vx_u32m1_b32(vid, (unsigned int)lane, vl);
            todo = __riscv_vmand_mm_b32(todo, __riscv_vmnot_m_b32(is_lane, vl), vl);
            lane = __riscv_vfirst_m_b32(todo, vl);
        }

        x += (int)vl;
    }
}
