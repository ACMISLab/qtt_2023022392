/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2511
 * Dataset record id: teacher::codenet_5ac2d388406eb01b_simple_seed::grounded_direct_v1
 * sample_id: codenet_5ac2d388406eb01b_simple_seed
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
int count_open_neighbors(const char *map, int h, int w, int x, int y) {
    int count = 0;
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        if (0 <= nx && nx < h && 0 <= ny && ny < w && *(map + nx * w + ny) != 'X') {
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_open_neighbors(const char *map, int h, int w, int x, int y)
{
    if (h <= 0 || w <= 0) {
        return 0;
    }

    size_t vl32 = __riscv_vsetvl_e32m1(4);

    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };

    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx, vl32);
    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy, vl32);

    vint32m1_t vnx = __riscv_vadd_vx_i32m1(vdx, (int32_t)x, vl32);
    vint32m1_t vny = __riscv_vadd_vx_i32m1(vdy, (int32_t)y, vl32);

    vbool32_t m_nx_ge0 = __riscv_vmsge_vx_i32m1_b32(vnx, (int32_t)0, vl32);
    vbool32_t m_nx_lth = __riscv_vmslt_vx_i32m1_b32(vnx, (int32_t)h, vl32);
    vbool32_t m_ny_ge0 = __riscv_vmsge_vx_i32m1_b32(vny, (int32_t)0, vl32);
    vbool32_t m_ny_ltw = __riscv_vmslt_vx_i32m1_b32(vny, (int32_t)w, vl32);

    vbool32_t m_inb = __riscv_vmand_mm_b32(m_nx_ge0, m_nx_lth, vl32);
    m_inb = __riscv_vmand_mm_b32(m_inb, m_ny_ge0, vl32);
    m_inb = __riscv_vmand_mm_b32(m_inb, m_ny_ltw, vl32);

    vint32m1_t vrow = __riscv_vmul_vx_i32m1(vnx, (int32_t)w, vl32);
    vint32m1_t vidx_i32 = __riscv_vadd_vv_i32m1(vrow, vny, vl32);
    vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i32);

    size_t vl8 = __riscv_vsetvl_e8mf4(vl32);
    vuint8mf4_t vch =
        __riscv_vluxei32_v_u8mf4_m(m_inb, (const uint8_t *)map, vidx, vl8);

    vbool32_t m_not_x = __riscv_vmsne_vx_u8mf4_b32(vch, (uint8_t)'X', vl8);
    vbool32_t m_open = __riscv_vmand_mm_b32(m_inb, m_not_x, vl8);

    vl32 = __riscv_vsetvl_e32m1(4);
    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl32);
    vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl32);
    vint32m1_t vok = __riscv_vmerge_vvm_i32m1(v0, v1, m_open, vl32);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vok, v0, vl32);

    int32_t sumv[4];
    __riscv_vse32_v_i32m1(sumv, vsum, vl32);
    return (int)sumv[0];
}
