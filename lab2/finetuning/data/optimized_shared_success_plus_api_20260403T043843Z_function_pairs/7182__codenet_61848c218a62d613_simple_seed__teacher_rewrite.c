/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7182
 * Dataset record id: teacher::codenet_61848c218a62d613_simple_seed::whitelist_strict_v1
 * sample_id: codenet_61848c218a62d613_simple_seed
 * split: val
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
void mark_open_neighbors(int h, int w, char *f, int x, int y) {
    if (x < 0 || x >= h || y < 0 || y >= w) return;
    int center = x * w + y;
    if (f[center] != '.') return;
    f[center] = '7';
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        if (nx < 0 || nx >= h || ny < 0 || ny >= w) continue;
        int npos = nx * w + ny;
        if (f[npos] == '.') f[npos] = '7';
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_open_neighbors(int h, int w, char *f, int x, int y)
{
    if (x < 0 || x >= h || y < 0 || y >= w) return;

    int center = x * w + y;
    if (f[center] != '.') return;
    f[center] = '7';

    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };

    size_t vl = __riscv_vsetvl_e32m4((size_t)4);

    vint32m4_t dxv = __riscv_vle32_v_i32m4(dx, vl);
    vint32m4_t dyv = __riscv_vle32_v_i32m4(dy, vl);

    vint32m4_t nxv = __riscv_vadd_vx_i32m4(dxv, (int32_t)x, vl);
    vint32m4_t nyv = __riscv_vadd_vx_i32m4(dyv, (int32_t)y, vl);

    vbool8_t mx0 = __riscv_vmsge_vx_i32m4_b8(nxv, 0, vl);
    vbool8_t mx1 = __riscv_vmslt_vx_i32m4_b8(nxv, (int32_t)h, vl);
    vbool8_t my0 = __riscv_vmsge_vx_i32m4_b8(nyv, 0, vl);
    vbool8_t my1 = __riscv_vmslt_vx_i32m4_b8(nyv, (int32_t)w, vl);
    vbool8_t mxy = __riscv_vmand_mm_b8(__riscv_vmand_mm_b8(mx0, mx1, vl), __riscv_vmand_mm_b8(my0, my1, vl), vl);

    vint32m4_t nposv = __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(nxv, (int32_t)w, vl), nyv, vl);
    uint32_t idx_buf[4];
    __riscv_vse32_v_i32m4((int32_t *)idx_buf, nposv, vl);
    vuint32m4_t idx = __riscv_vle32_v_u32m4(idx_buf, vl);

    vuint8m1_t cur = __riscv_vluxei32_v_u8m1_m(mxy, (const uint8_t *)f, idx, vl);
    vbool8_t mdot = __riscv_vmseq_vx_u8m1_b8(cur, (uint8_t)'.', vl);
    vbool8_t mset = __riscv_vmand_mm_b8(mxy, mdot, vl);

    vuint8m1_t v7 = __riscv_vmv_v_x_u8m1((uint8_t)'7', vl);
    __riscv_vsuxei32_v_u8m1_m(mset, (uint8_t *)f, idx, v7, vl);
}
