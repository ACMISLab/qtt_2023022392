/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3807
 * Dataset record id: teacher::codenet_9221ef2ac37c24bb_simple_seed::grounded_direct_v1
 * sample_id: codenet_9221ef2ac37c24bb_simple_seed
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
int func(int y, int x, int h, int w, const char *map) {
    int ny, nx;
    int count = 0;
    for (int i = 0; i < 4; ++i) {
        ny = y + (i == 0) - (i == 1);
        nx = x + (i == 2) - (i == 3);
        if (0 <= ny && ny < h && 0 <= nx && nx < w && map[ny * w + nx] == '.') {
            count++;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int func(int y, int x, int h, int w, const char *map)
{
    if (h <= 0 || w <= 0) {
        return 0;
    }

    const int32_t dy[4] = { 1, -1, 0, 0 };
    const int32_t dx[4] = { 0, 0, 1, -1 };

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy, vl);
    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx, vl);

    vint32m1_t vny = __riscv_vadd_vx_i32m1(vdy, y, vl);
    vint32m1_t vnx = __riscv_vadd_vx_i32m1(vdx, x, vl);

    vbool32_t m_ny_ge0 = __riscv_vmsge_vx_i32m1_b32(vny, 0, vl);
    vbool32_t m_ny_lt_h = __riscv_vmslt_vx_i32m1_b32(vny, h, vl);
    vbool32_t m_nx_ge0 = __riscv_vmsge_vx_i32m1_b32(vnx, 0, vl);
    vbool32_t m_nx_lt_w = __riscv_vmslt_vx_i32m1_b32(vnx, w, vl);

    vbool32_t m_in = __riscv_vmand_mm_b32(m_ny_ge0, m_ny_lt_h, vl);
    m_in = __riscv_vmand_mm_b32(m_in, m_nx_ge0, vl);
    m_in = __riscv_vmand_mm_b32(m_in, m_nx_lt_w, vl);

    vint32m1_t vrow = __riscv_vmul_vx_i32m1(vny, w, vl);
    vint32m1_t vidx = __riscv_vadd_vv_i32m1(vrow, vnx, vl);
    vuint32m1_t uidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx);

    vuint8mf4_t vmap = __riscv_vluxei32_v_u8mf4_m(m_in, (const uint8_t *)map, uidx, vl);
    vbool32_t m_dot = __riscv_vmseq_vx_u8mf4_b32(vmap, (uint8_t)'.', vl);
    m_dot = __riscv_vmand_mm_b32(m_in, m_dot, vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vflags = __riscv_vmerge_vvm_i32m1(vzero, vone, m_dot, vl);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vflags, vacc, vl);
    int32_t out0 = 0;
    __riscv_vse32_v_i32m1(&out0, vred, 1);
    return (int)out0;
}
