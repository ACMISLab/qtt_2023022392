/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3990
 * Dataset record id: teacher::codenet_993e636b23bd87b1_simple_seed::grounded_direct_v1
 * sample_id: codenet_993e636b23bd87b1_simple_seed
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
int relax_maze_neighbors(const char *maze, int *d, int rows, int cols, int pos) {
    int x = pos / cols;
    int y = pos % cols;
    int base = d[pos];
    int added = 0;
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        int npos = nx * cols + ny;
        if (nx >= 0 && nx < rows && ny >= 0 && ny < cols && maze[npos] != 'X' && d[npos] < 0) {
            d[npos] = base + 1;
            ++added;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_maze_neighbors(const char *maze, int *d, int rows, int cols, int pos)
{
    int x = pos / cols;
    int y = pos - x * cols;
    int base = d[pos];

    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t added_acc = __riscv_vmv_v_x_u32m4(0, vlmax);

    int idx = 0;
    while (idx < 4) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(4 - idx));

        vint32m4_t vdx = __riscv_vle32_v_i32m4(dx + idx, vl);
        vint32m4_t vdy = __riscv_vle32_v_i32m4(dy + idx, vl);

        vint32m4_t vnx = __riscv_vadd_vx_i32m4(vdx, (int32_t)x, vl);
        vint32m4_t vny = __riscv_vadd_vx_i32m4(vdy, (int32_t)y, vl);

        vbool8_t m = __riscv_vmsge_vx_i32m4_b8(vnx, 0, vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmslt_vx_i32m4_b8(vnx, rows, vl), vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmsge_vx_i32m4_b8(vny, 0, vl), vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmslt_vx_i32m4_b8(vny, cols, vl), vl);

        vint32m4_t vnpos = __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vnx, (int32_t)cols, vl), vny, vl);
        vuint32m4_t idx8 = __riscv_vreinterpret_v_i32m4_u32m4(vnpos);
        vuint32m4_t idx32 = __riscv_vmul_vx_u32m4(idx8, (uint32_t)sizeof(int32_t), vl);

        vint8m1_t vmaze = __riscv_vloxei32_v_i8m1_m(m, (const int8_t *)maze, idx8, vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmsne_vx_i8m1_b8(vmaze, (int8_t)'X', vl), vl);

        vint32m4_t vd = __riscv_vloxei32_v_i32m4_m(m, (const int32_t *)d, idx32, vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmslt_vx_i32m4_b8(vd, 0, vl), vl);

        __riscv_vsoxei32_v_i32m4_m(m, (int32_t *)d, idx32, __riscv_vmv_v_x_i32m4((int32_t)(base + 1), vl), vl);

        vuint32m4_t inc = __riscv_vmv_v_x_u32m4(0, vl);
        inc = __riscv_vmerge_vxm_u32m4(inc, 1u, m, vl);
        added_acc = __riscv_vadd_vv_u32m4(added_acc, inc, vl);

        idx += (int)vl;
    }

    vuint32m1_t added_v =
        __riscv_vredsum_vs_u32m4_u32m1(added_acc, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    uint32_t added;
    __riscv_vse32_v_u32m1(&added, added_v, 1);
    return (int)added;
}
