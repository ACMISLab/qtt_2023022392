/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7317
 * Dataset record id: teacher::codenet_e431c22605f98bcc_simple_seed::grounded_direct_v1
 * sample_id: codenet_e431c22605f98bcc_simple_seed
 * split: test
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
int expand_simple_neighbors(int x, int y, int h, int w, const char *map, unsigned char *vis)
{
    int added = 0;
    for (int i = 0; i < 4; ++i) {
        int tx = x + (i == 0) - (i == 1);
        int ty = y + (i == 2) - (i == 3);
        if (tx < 1 || tx > h || ty < 1 || ty > w) {
            continue;
        }
        int idx = tx * (w + 1) + ty;
        if (vis[idx] || map[idx] == 'X') {
            continue;
        }
        vis[idx] = 1;
        ++added;
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_simple_neighbors(int x, int y, int h, int w, const char *map, unsigned char *vis)
{
    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };
    const int32_t stride = (int32_t)(w + 1);

    const size_t vl = __riscv_vsetvl_e32m4(4);

    const vint32m4_t vx = __riscv_vmv_v_x_i32m4((int32_t)x, vl);
    const vint32m4_t vy = __riscv_vmv_v_x_i32m4((int32_t)y, vl);
    const vint32m4_t vdx = __riscv_vle32_v_i32m4(dx, vl);
    const vint32m4_t vdy = __riscv_vle32_v_i32m4(dy, vl);

    const vint32m4_t vtx = __riscv_vadd_vv_i32m4(vx, vdx, vl);
    const vint32m4_t vty = __riscv_vadd_vv_i32m4(vy, vdy, vl);

    const vuint32m4_t vtx_m1_u =
        __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vadd_vx_i32m4(vtx, -1, vl));
    const vuint32m4_t vty_m1_u =
        __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vadd_vx_i32m4(vty, -1, vl));

    const vbool8_t mx = __riscv_vmsltu_vx_u32m4_b8(vtx_m1_u, (uint32_t)h, vl);
    const vbool8_t my = __riscv_vmsltu_vx_u32m4_b8(vty_m1_u, (uint32_t)w, vl);
    const vbool8_t minb = __riscv_vmand_mm_b8(mx, my, vl);

    const vint32m4_t vidx_i = __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vtx, stride, vl), vty, vl);
    const vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(vidx_i);

    const vuint8m1_t vvis = __riscv_vluxei32_v_u8m1_m(minb, (const uint8_t *)vis, vidx, vl);
    const vuint8m1_t vmap = __riscv_vluxei32_v_u8m1_m(minb, (const uint8_t *)map, vidx, vl);

    const vbool8_t mvis0 = __riscv_vmseq_vx_u8m1_b8(vvis, 0, vl);
    const vbool8_t mmap_ok = __riscv_vmsne_vx_u8m1_b8(vmap, (uint8_t)'X', vl);
    const vbool8_t madd = __riscv_vmand_mm_b8(minb, __riscv_vmand_mm_b8(mvis0, mmap_ok, vl), vl);

    const size_t added = __riscv_vcpop_m_b8(madd, vl);
    const vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
    __riscv_vsuxei32_v_u8m1_m(madd, (uint8_t *)vis, vidx, vone, vl);
    return (int)added;
}
