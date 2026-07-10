/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4777
 * Dataset record id: teacher::codenet_b9b9b849036eb7bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_b9b9b849036eb7bf_simple_seed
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
int expand_neighbors_once(const int *tiles, int *used, int Y, int X, int y, int x) {
    int ret = 0;
    for (int i = 0; i < 4; ++i) {
        int ny = y + (i == 0 ? -1 : (i == 1 ? 1 : 0));
        int nx = x + (i == 2 ? -1 : (i == 3 ? 1 : 0));
        if (ny < 0 || nx < 0 || ny >= Y || nx >= X) {
            continue;
        }
        int idx = ny * X + nx;
        if (used[idx] || tiles[idx] == 0) {
            continue;
        }
        used[idx] = 1;
        ret++;
    }
    return ret + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_neighbors_once(const int *tiles, int *used, int Y, int X, int y, int x)
{
    if (Y <= 0 || X <= 0) {
        return 1;
    }

    const int32_t dy[4] = { -1, 1, 0, 0 };
    const int32_t dx[4] = { 0, 0, -1, 1 };

    size_t vl = __riscv_vsetvl_e32m1((size_t)4);

    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy, vl);
    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx, vl);
    vint32m1_t vny = __riscv_vadd_vx_i32m1(vdy, (int32_t)y, vl);
    vint32m1_t vnx = __riscv_vadd_vx_i32m1(vdx, (int32_t)x, vl);

    vbool32_t my_ge0 = __riscv_vmsge_vx_i32m1_b32(vny, 0, vl);
    vbool32_t my_ltY = __riscv_vmslt_vx_i32m1_b32(vny, (int32_t)Y, vl);
    vbool32_t mx_ge0 = __riscv_vmsge_vx_i32m1_b32(vnx, 0, vl);
    vbool32_t mx_ltX = __riscv_vmslt_vx_i32m1_b32(vnx, (int32_t)X, vl);

    vbool32_t mvalid = __riscv_vmand_mm_b32(my_ge0, my_ltY, vl);
    mvalid = __riscv_vmand_mm_b32(mvalid, mx_ge0, vl);
    mvalid = __riscv_vmand_mm_b32(mvalid, mx_ltX, vl);

    // idx = ny * X + nx (only used under mvalid).
    vint32m1_t vidx = __riscv_vmul_vx_i32m1(vny, (int32_t)X, vl);
    vidx = __riscv_vadd_vv_i32m1(vidx, vnx, vl);

    vuint32m1_t uidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
    vuint32m1_t uidx_bytes = __riscv_vsll_vx_u32m1(uidx, 2, vl);

    // Masked gathers.
    vint32m1_t vused = __riscv_vluxei32_v_i32m1_m(mvalid, (const int32_t *)used, uidx_bytes, vl);
    vint32m1_t vtiles = __riscv_vluxei32_v_i32m1_m(mvalid, (const int32_t *)tiles, uidx_bytes, vl);

    vbool32_t mused0 = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
    vbool32_t mtilesnz = __riscv_vmsne_vx_i32m1_b32(vtiles, 0, vl);
    vbool32_t mdo = __riscv_vmand_mm_b32(mvalid, mused0, vl);
    mdo = __riscv_vmand_mm_b32(mdo, mtilesnz, vl);

    // Masked scatter store of 1 to used[idx].
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    __riscv_vsuxei32_v_i32m1_m(mdo, (int32_t *)used, uidx_bytes, vone, vl);

    unsigned int ret = (unsigned int)__riscv_vcpop_m_b32(mdo, vl);
    return (int)ret + 1;
}
