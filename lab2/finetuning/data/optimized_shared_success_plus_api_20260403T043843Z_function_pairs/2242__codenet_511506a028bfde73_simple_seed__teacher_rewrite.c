/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2242
 * Dataset record id: teacher::codenet_511506a028bfde73_simple_seed::grounded_direct_v1
 * sample_id: codenet_511506a028bfde73_simple_seed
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
void apply_gravity_5cols(int h, int board[restrict][5]) {
    for (int j = 0; j < 5; ++j) {
        int write = h - 1;
        for (int i = h - 1; i >= 0; --i) {
            int v = board[i][j];
            if (v != 0) {
                board[write][j] = v;
                --write;
            }
        }
        for (int i = write; i >= 0; --i) {
            board[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_gravity_5cols(int h, int board[restrict][5])
{
    if (h <= 0) {
        return;
    }

    const size_t vl = __riscv_vsetvl_e32m2((size_t)5);
    vuint32m2_t vcol = __riscv_vid_v_u32m2(vl);

    vint32m2_t vwrite = __riscv_vmv_v_x_i32m2(h - 1, vl);
    int32_t *base = (int32_t *)&board[0][0];

    for (int i = h - 1; i >= 0; --i) {
        const int32_t *rowp = (const int32_t *)board[i];
        vint32m2_t v = __riscv_vle32_v_i32m2(rowp, vl);
        vbool16_t m_nz = __riscv_vmsne_vx_i32m2_b16(v, 0, vl);

        vuint32m2_t vrow_u = __riscv_vreinterpret_v_i32m2_u32m2(vwrite);
        vuint32m2_t idx = __riscv_vmul_vx_u32m2(vrow_u, 5, vl);
        idx = __riscv_vadd_vv_u32m2(idx, vcol, vl);
        idx = __riscv_vsll_vx_u32m2(idx, 2, vl);

        __riscv_vsoxei32_v_i32m2_m(m_nz, base, idx, v, vl);
        vwrite = __riscv_vsub_vx_i32m2_m(m_nz, vwrite, 1, vl);
    }

    int32_t write_arr[5];
    __riscv_vse32_v_i32m2(write_arr, vwrite, vl);

    int max_write = write_arr[0];
    for (int k = 1; k < 5; ++k) {
        if (write_arr[k] > max_write) {
            max_write = write_arr[k];
        }
    }

    vint32m2_t z = __riscv_vmv_v_x_i32m2(0, vl);
    for (int r = 0; r <= max_write; ++r) {
        vbool16_t m_zero = __riscv_vmsge_vx_i32m2_b16(vwrite, r, vl);
        __riscv_vse32_v_i32m2_m(m_zero, (int32_t *)board[r], z, vl);
    }
}
