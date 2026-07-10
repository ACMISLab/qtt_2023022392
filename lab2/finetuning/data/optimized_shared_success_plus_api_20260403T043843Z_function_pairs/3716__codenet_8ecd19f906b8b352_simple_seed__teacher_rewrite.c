/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3716
 * Dataset record id: teacher::codenet_8ecd19f906b8b352_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ecd19f906b8b352_simple_seed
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
int mark_open_neighbors(int H, int W, int h, int w, const char *s, int *vis) {
    int i;
    int added = 0;
    for (i = 0; i < 4; ++i) {
        int nh = h + (i == 1) - (i == 0);
        int nw = w + (i == 3) - (i == 2);
        int idx = nh * W + nw;
        if (nh >= 0 && nh < H && nw >= 0 && nw < W &&
            !vis[idx] && s[idx] == '.') {
            vis[idx] = 1;
            ++added;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_open_neighbors(int H, int W, int h, int w, const char *s, int *vis)
{
    const int32_t dh_arr[4] = { -1, 1, 0, 0 };
    const int32_t dw_arr[4] = { 0, 0, -1, 1 };

    const size_t vl = __riscv_vsetvl_e32m1((size_t)4);

    const vint32m1_t vdh = __riscv_vle32_v_i32m1(dh_arr, vl);
    const vint32m1_t vdw = __riscv_vle32_v_i32m1(dw_arr, vl);

    const vint32m1_t vnh = __riscv_vadd_vx_i32m1(vdh, (int32_t)h, vl);
    const vint32m1_t vnw = __riscv_vadd_vx_i32m1(vdw, (int32_t)w, vl);

    vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vnh, 0, vl);
    m = __riscv_vmand_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(vnh, (int32_t)H, vl), vl);
    m = __riscv_vmand_mm_b32(m, __riscv_vmsge_vx_i32m1_b32(vnw, 0, vl), vl);
    m = __riscv_vmand_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(vnw, (int32_t)W, vl), vl);

    const vint32m1_t vidx =
        __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vnh, (int32_t)W, vl), vnw, vl);

    const vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
    const vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vidx_u, 2, vl);

    const vint32m1_t vvis = __riscv_vluxei32_v_i32m1_m(m, (const int32_t *)vis, vidx_bytes, vl);

    const vbool32_t m_vis0 = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
    vbool32_t m2 = __riscv_vmand_mm_b32(m, m_vis0, vl);

    const vuint8mf4_t vch = __riscv_vluxei32_v_u8mf4_m(m2, (const uint8_t *)s, vidx_u, vl);

    const vbool32_t m_dot = __riscv_vmseq_vx_u8mf4_b32(vch, (uint8_t)'.', vl);
    const vbool32_t m_final = __riscv_vmand_mm_b32(m2, m_dot, vl);

    const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);
    __riscv_vsuxei32_v_i32m1_m(m_final, (int32_t *)vis, vidx_bytes, vone32, vl);

    return (int)__riscv_vcpop_m_b32(m_final, vl);
}
