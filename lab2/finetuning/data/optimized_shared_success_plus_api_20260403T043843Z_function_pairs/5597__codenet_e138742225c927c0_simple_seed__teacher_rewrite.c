/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5597
 * Dataset record id: teacher::codenet_e138742225c927c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_e138742225c927c0_simple_seed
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
void update_stone(int H, int W, const int *restrict next_stone_row, int *restrict stone) {
    for (int i = H - 1; i >= 0; --i) {
        int row_base = i * W;
        for (int j = 0; j < W; ++j) {
            int idx = row_base + j;
            int src_row = next_stone_row[idx];
            stone[idx] = (src_row == -1) ? -1 : stone[src_row * W + j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_stone(int H, int W, const int *restrict next_stone_row,
                  int *restrict stone)
{
    for (int i = H - 1; i >= 0; --i) {
        int row_base = i * W;
        int j = 0;
        while (j < W) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - j));

            const uint32_t *src_ptr =
                (const uint32_t *)(next_stone_row + row_base + j);
            vuint32m1_t vsrc = __riscv_vle32_v_u32m1(src_ptr, vl);
            vbool32_t mvalid =
                __riscv_vmsne_vx_u32m1_b32(vsrc, 0xFFFFFFFFu, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vuint32m1_t vrow = __riscv_vmul_vx_u32m1(vsrc, (uint32_t)W, vl);
            vuint32m1_t vidx = __riscv_vadd_vv_u32m1(vrow, vcol, vl);
            vuint32m1_t idx_bytes = __riscv_vsll_vx_u32m1(vidx, 2, vl);

            vint32m1_t vload = __riscv_vloxei32_v_i32m1_m(
                mvalid, (const int32_t *)stone, idx_bytes, vl);

            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vneg1, vload, mvalid, vl);

            __riscv_vse32_v_i32m1((int32_t *)(stone + row_base + j), vout, vl);
            j += (int)vl;
        }
    }
}
