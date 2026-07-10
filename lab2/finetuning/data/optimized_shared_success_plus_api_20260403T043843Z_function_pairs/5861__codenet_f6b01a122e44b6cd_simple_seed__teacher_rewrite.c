/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5861
 * Dataset record id: teacher::codenet_f6b01a122e44b6cd_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6b01a122e44b6cd_simple_seed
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
int mark_neighbors_simple(int n, int map[n][n], int x, int y, const int dx[4], const int dy[4]) {
    int ans = 0;
    map[x][y] = 2;
    for (int i = 0; i < 4; ++i) {
        int nx = x + dx[i];
        int ny = y + dy[i];
        if (nx >= 0 && nx < n && ny >= 0 && ny < n && map[nx][ny] == 1) {
            ++ans;
            map[nx][ny] = 2;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_neighbors_simple(int n, int map[n][n], int x, int y, const int dx[4], const int dy[4])
{
    map[x][y] = 2;

    uint32_t offs[4];
    int32_t inb[4];
    for (int i = 0; i < 4; ++i) {
        int nx = x + dx[i];
        int ny = y + dy[i];
        int ok = (nx >= 0 && nx < n && ny >= 0 && ny < n);
        inb[i] = ok;
        offs[i] = ok ? (uint32_t)((uint32_t)(nx * n + ny) * 4u) : 0u;
    }

    size_t vl = __riscv_vsetvl_e32m1(4);
    vuint32m1_t voff = __riscv_vle32_v_u32m1((const uint32_t *)offs, vl);
    vint32m1_t vinb = __riscv_vle32_v_i32m1((const int32_t *)inb, vl);
    vbool32_t m_in = __riscv_vmseq_vx_i32m1_b32(vinb, 1, vl);

    int32_t *base = (int32_t *)&map[0][0];
    vint32m1_t vval = __riscv_vluxei32_v_i32m1((const int32_t *)base, voff, vl);
    vbool32_t m_is1 = __riscv_vmseq_vx_i32m1_b32(vval, 1, vl);
    vbool32_t m_hit = __riscv_vmand_mm_b32(m_in, m_is1, vl);

    vint32m1_t vtwo = __riscv_vmv_v_x_i32m1(2, vl);
    __riscv_vsuxei32_v_i32m1_m(m_hit, base, voff, vtwo, vl);

    return (int)__riscv_vcpop_m_b32(m_hit, vl);
}
