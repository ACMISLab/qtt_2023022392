/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5498
 * Dataset record id: teacher::codenet_da80807661620d28_simple_seed::grounded_direct_v1
 * sample_id: codenet_da80807661620d28_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int bfs_step_if_reachable(const char *map, int *flag, int m, int n, int start, int target) {
    int x = start / n;
    int y = start % n;
    int i;
    flag[start] = 1;
    for (i = 0; i < 4; ++i) {
        int nxtx = x + (i == 0) - (i == 1);
        int nxty = y + (i == 2) - (i == 3);
        int idx;
        if (nxtx < 0 || nxty < 0 || nxtx >= m || nxty >= n) continue;
        idx = nxtx * n + nxty;
        if (flag[idx] || map[idx] == 'X') continue;
        flag[idx] = 1;
        if (idx == target) return 1;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_step_if_reachable(const char *map, int *flag, int m, int n, int start, int target)
{
    int x = start / n;
    int y = start % n;

    flag[start] = 1;

    const uint32_t dr[4] = { 1u, (uint32_t)-1, 0u, 0u };
    const uint32_t dc[4] = { 0u, 0u, 1u, (uint32_t)-1 };

    size_t vl = __riscv_vsetvl_e32m4(4);
    vuint32m4_t vrow = __riscv_vmv_v_x_u32m4((uint32_t)x, vl);
    vuint32m4_t vcol = __riscv_vmv_v_x_u32m4((uint32_t)y, vl);
    vuint32m4_t vdr = __riscv_vle32_v_u32m4(dr, vl);
    vuint32m4_t vdc = __riscv_vle32_v_u32m4(dc, vl);

    vuint32m4_t vnr = __riscv_vadd_vv_u32m4(vrow, vdr, vl);
    vuint32m4_t vnc = __riscv_vadd_vv_u32m4(vcol, vdc, vl);

    vbool8_t mr = __riscv_vmsltu_vx_u32m4_b8(vnr, (uint32_t)m, vl);
    vbool8_t mc = __riscv_vmsltu_vx_u32m4_b8(vnc, (uint32_t)n, vl);
    vbool8_t minb = __riscv_vmand_mm_b8(mr, mc, vl);

    vuint32m4_t vidx = __riscv_vmul_vx_u32m4(vnr, (uint32_t)n, vl);
    vidx = __riscv_vadd_vv_u32m4(vidx, vnc, vl);

    const vbool8_t minb_not = __riscv_vmnot_m_b8(minb, vl);
    vidx = __riscv_vmerge_vxm_u32m4(vidx, (uint32_t)start, minb_not, vl);

    const size_t vl8 = __riscv_vsetvl_e8m1(4);
    const vuint8m1_t vch = __riscv_vluxei32_v_u8m1((const uint8_t *)map, vidx, vl8);
    const vbool8_t mopen = __riscv_vmsne_vx_u8m1_b8(vch, (uint8_t)'X', vl8);

    vl = __riscv_vsetvl_e32m4(4);
    const vuint32m4_t voff = __riscv_vsll_vx_u32m4(vidx, 2, vl);
    const vint32m4_t vflag = __riscv_vluxei32_v_i32m4((const int32_t *)flag, voff, vl);
    const vbool8_t munset = __riscv_vmseq_vx_i32m4_b8(vflag, 0, vl);

    vbool8_t melig = __riscv_vmand_mm_b8(minb, mopen, vl);
    melig = __riscv_vmand_mm_b8(melig, munset, vl);

    const vbool8_t meq = __riscv_vmseq_vx_u32m4_b8(vidx, (uint32_t)target, vl);
    const vbool8_t mhit = __riscv_vmand_mm_b8(melig, meq, vl);
    const long first = __riscv_vfirst_m_b8(mhit, vl);

    const vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
    if (first >= 0) {
        const vuint32m4_t vlane = __riscv_vid_v_u32m4(vl);
        const vbool8_t m_le = __riscv_vmsltu_vx_u32m4_b8(vlane, (uint32_t)(first + 1), vl);
        const vbool8_t mupd = __riscv_vmand_mm_b8(melig, m_le, vl);
        __riscv_vsuxei32_v_i32m4_m(mupd, (int32_t *)flag, voff, vone, vl);
        return 1;
    }

    __riscv_vsuxei32_v_i32m4_m(melig, (int32_t *)flag, voff, vone, vl);
    return -1;
}
