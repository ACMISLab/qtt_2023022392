/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5497
 * Dataset record id: teacher::codenet_da7edeec2590c8b4_simple_seed::grounded_direct_v1
 * sample_id: codenet_da7edeec2590c8b4_simple_seed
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
int expand_frontier_step(const char *maze, int *data, int h, int w, int cur_idx, char target) {
    int cy = cur_idx / w;
    int cx = cur_idx % w;
    int base = data[cur_idx];
    int k;
    if (maze[cur_idx] == target) {
        return 1;
    }
    for (k = 0; k < 4; ++k) {
        int ny = cy + (k == 1) - (k == 0);
        int nx = cx + (k == 3) - (k == 2);
        if (ny >= 0 && ny < h && nx >= 0 && nx < w) {
            int nidx = ny * w + nx;
            if (maze[nidx] != 'X' && data[nidx] == -1) {
                data[nidx] = base + 1;
            }
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_frontier_step(const char *maze, int *data, int h, int w, int cur_idx, char target)
{
    int cy = cur_idx / w;
    int cx = cur_idx % w;
    int base = data[cur_idx];

    if (maze[cur_idx] == target) {
        return 1;
    }

    const uint32_t dy[4] = { (uint32_t)-1, 1u, 0u, 0u };
    const uint32_t dx[4] = { 0u, 0u, (uint32_t)-1, 1u };

    size_t vl = __riscv_vsetvl_e32m4(4);
    vuint32m4_t vcy = __riscv_vmv_v_x_u32m4((uint32_t)cy, vl);
    vuint32m4_t vcx = __riscv_vmv_v_x_u32m4((uint32_t)cx, vl);
    vuint32m4_t vdy = __riscv_vle32_v_u32m4(dy, vl);
    vuint32m4_t vdx = __riscv_vle32_v_u32m4(dx, vl);

    vuint32m4_t vny = __riscv_vadd_vv_u32m4(vcy, vdy, vl);
    vuint32m4_t vnx = __riscv_vadd_vv_u32m4(vcx, vdx, vl);

    vbool8_t my = __riscv_vmsltu_vx_u32m4_b8(vny, (uint32_t)h, vl);
    vbool8_t mx = __riscv_vmsltu_vx_u32m4_b8(vnx, (uint32_t)w, vl);
    vbool8_t minb = __riscv_vmand_mm_b8(my, mx, vl);

    vuint32m4_t vidx = __riscv_vmul_vx_u32m4(vny, (uint32_t)w, vl);
    vidx = __riscv_vadd_vv_u32m4(vidx, vnx, vl);

    const vbool8_t minb_not = __riscv_vmnot_m_b8(minb, vl);
    vidx = __riscv_vmerge_vxm_u32m4(vidx, (uint32_t)cur_idx, minb_not, vl);

    const size_t vl8 = __riscv_vsetvl_e8m1(4);
    const vuint8m1_t vch = __riscv_vluxei32_v_u8m1((const uint8_t *)maze, vidx, vl8);
    const vbool8_t mopen = __riscv_vmsne_vx_u8m1_b8(vch, (uint8_t)'X', vl8);

    vl = __riscv_vsetvl_e32m4(4);
    const vuint32m4_t voff = __riscv_vsll_vx_u32m4(vidx, 2, vl);
    const vint32m4_t vdata = __riscv_vluxei32_v_i32m4((const int32_t *)data, voff, vl);
    const vbool8_t munvis = __riscv_vmseq_vx_i32m4_b8(vdata, -1, vl);

    vbool8_t mupd = __riscv_vmand_mm_b8(minb, mopen, vl);
    mupd = __riscv_vmand_mm_b8(mupd, munvis, vl);

    const vint32m4_t vnew = __riscv_vmv_v_x_i32m4((int32_t)(base + 1), vl);
    __riscv_vsuxei32_v_i32m4_m(mupd, (int32_t *)data, voff, vnew, vl);

    return 0;
}
