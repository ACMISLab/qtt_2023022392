/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1929
 * Dataset record id: teacher::codenet_453ffeb185e0e74e_simple_seed::grounded_direct_v1
 * sample_id: codenet_453ffeb185e0e74e_simple_seed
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
int expand_maze_step(const char *maze, int *d, int width, int height, int x, int y) {
    int base = y * width + x;
    int pushed = 0;
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        int idx = ny * width + nx;
        if ((unsigned)nx < (unsigned)width && (unsigned)ny < (unsigned)height && maze[idx] != 'X' && d[idx] < 0) {
            d[idx] = d[base] + 1;
            ++pushed;
        }
    }
    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_maze_step(const char *maze, int *d, int width, int height, int x, int y) {
    int base = y * width + x;
    static const int32_t dx[4] = {1, -1, 0, 0};
    static const int32_t dy[4] = {0, 0, 1, -1};

    size_t vl = __riscv_vsetvl_e32m4(4);

    vint32m4_t vdx = __riscv_vle32_v_i32m4(dx, vl);
    vint32m4_t vdy = __riscv_vle32_v_i32m4(dy, vl);
    vint32m4_t vnx = __riscv_vadd_vx_i32m4(vdx, x, vl);
    vint32m4_t vny = __riscv_vadd_vx_i32m4(vdy, y, vl);
    vint32m4_t vidx =
        __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vny, width, vl), vnx, vl);

    vuint32m4_t vnx_u = __riscv_vreinterpret_v_i32m4_u32m4(vnx);
    vuint32m4_t vny_u = __riscv_vreinterpret_v_i32m4_u32m4(vny);
    vbool8_t mx = __riscv_vmsltu_vx_u32m4_b8(vnx_u, (uint32_t)width, vl);
    vbool8_t my = __riscv_vmsltu_vx_u32m4_b8(vny_u, (uint32_t)height, vl);
    vbool8_t mb = __riscv_vmand_mm_b8(mx, my, vl);

    vuint32m4_t vidx_u = __riscv_vreinterpret_v_i32m4_u32m4(vidx);

    vint8m1_t vmaze = __riscv_vluxei32_v_i8m1_m(mb, (const int8_t *)maze, vidx_u, vl);
    vbool8_t mnotx = __riscv_vmsne_vx_i8m1_b8(vmaze, 'X', vl);

    vint32m4_t vdist = __riscv_vluxei32_v_i32m4_m(mb, (const int32_t *)d, vidx_u, vl);
    vbool8_t mdneg = __riscv_vmslt_vx_i32m4_b8(vdist, 0, vl);

    vbool8_t mtmp = __riscv_vmand_mm_b8(mb, mnotx, vl);
    vbool8_t mall = __riscv_vmand_mm_b8(mtmp, mdneg, vl);

    int32_t new_dist = ((const int32_t *)d)[base] + 1;
    vint32m4_t vnew = __riscv_vmv_v_x_i32m4(new_dist, vl);
    __riscv_vsuxei32_v_i32m4_m(mall, (int32_t *)d, vidx_u, vnew, vl);

    return (int)__riscv_vcpop_m_b8(mall, vl);
}
