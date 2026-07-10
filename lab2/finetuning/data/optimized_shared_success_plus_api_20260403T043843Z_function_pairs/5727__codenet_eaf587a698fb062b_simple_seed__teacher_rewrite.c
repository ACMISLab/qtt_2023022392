/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5727
 * Dataset record id: teacher::codenet_eaf587a698fb062b_simple_seed::grounded_direct_v1
 * sample_id: codenet_eaf587a698fb062b_simple_seed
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
int expand_neighbors(int idx, int prev_dir, int h, int w, const char *s, unsigned char *d)
{
    int tx = idx / w;
    int ty = idx % w;
    int added = 0;
    for (int r = 0; r < 4; ++r) {
        int diff = prev_dir - r;
        int sx = tx + (r == 2) - (r == 0);
        int sy = ty + (r == 1) - (r == 3);
        int pos = sx * w + sy;
        if ((diff == 2 || diff == -2) || (unsigned)sx >= (unsigned)h || (unsigned)sy >= (unsigned)w || s[pos] == 'X' || d[pos] != 0) continue;
        d[pos] = 1;
        ++added;
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_neighbors(int idx, int prev_dir, int h, int w, const char *s, unsigned char *d)
{
    int tx = idx / w;
    int ty = idx % w;

    const uint32_t dx_base[4] = {(uint32_t)-1, 0u, 1u, 0u};
    const uint32_t dy_base[4] = {0u, 1u, 0u, (uint32_t)-1};
    const int32_t nr_base[4] = {0, -1, -2, -3};

    size_t vl = __riscv_vsetvl_e32m4(4);
    vuint32m4_t vtx = __riscv_vmv_v_x_u32m4((uint32_t)tx, vl);
    vuint32m4_t vty = __riscv_vmv_v_x_u32m4((uint32_t)ty, vl);
    vuint32m4_t vdx = __riscv_vle32_v_u32m4(dx_base, vl);
    vuint32m4_t vdy = __riscv_vle32_v_u32m4(dy_base, vl);
    vint32m4_t vnr = __riscv_vle32_v_i32m4(nr_base, vl);

    vuint32m4_t vsx = __riscv_vadd_vv_u32m4(vtx, vdx, vl);
    vuint32m4_t vsy = __riscv_vadd_vv_u32m4(vty, vdy, vl);
    vint32m4_t vdiff = __riscv_vadd_vx_i32m4(vnr, (int32_t)prev_dir, vl);

    vbool8_t m_d2 = __riscv_vmseq_vx_i32m4_b8(vdiff, 2, vl);
    vbool8_t m_dm2 = __riscv_vmseq_vx_i32m4_b8(vdiff, -2, vl);
    vbool8_t m_not_opp = __riscv_vmnot_m_b8(__riscv_vmor_mm_b8(m_d2, m_dm2, vl), vl);

    vbool8_t m_inx = __riscv_vmsltu_vx_u32m4_b8(vsx, (uint32_t)h, vl);
    vbool8_t m_iny = __riscv_vmsltu_vx_u32m4_b8(vsy, (uint32_t)w, vl);
    vbool8_t m_in = __riscv_vmand_mm_b8(m_inx, m_iny, vl);
    vbool8_t m_pre = __riscv_vmand_mm_b8(m_not_opp, m_in, vl);

    vuint32m4_t vpos = __riscv_vmul_vx_u32m4(vsx, (uint32_t)w, vl);
    vpos = __riscv_vadd_vv_u32m4(vpos, vsy, vl);
    vpos = __riscv_vmerge_vxm_u32m4(vpos, 0u, __riscv_vmnot_m_b8(m_pre, vl), vl);

    size_t vl8 = __riscv_vsetvl_e8m1(4);
    vuint8m1_t vs = __riscv_vluxei32_v_u8m1((const uint8_t *)s, vpos, vl8);
    vuint8m1_t vd = __riscv_vluxei32_v_u8m1((const uint8_t *)d, vpos, vl8);

    vbool8_t m_not_x = __riscv_vmsne_vx_u8m1_b8(vs, (uint8_t)'X', vl8);
    vbool8_t m_d_zero = __riscv_vmseq_vx_u8m1_b8(vd, 0, vl8);

    vbool8_t m_ok = __riscv_vmand_mm_b8(m_pre, m_not_x, vl8);
    m_ok = __riscv_vmand_mm_b8(m_ok, m_d_zero, vl8);

    vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl8);
    __riscv_vsuxei32_v_u8m1_m(m_ok, (uint8_t *)d, vpos, vone, vl8);
    return (int)__riscv_vcpop_m_b8(m_ok, vl8);
}
