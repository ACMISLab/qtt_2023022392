/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3307
 * Dataset record id: teacher::codenet_7d8ee20b8eda8f98_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d8ee20b8eda8f98_simple_seed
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
int expand_frontier4(int *dist, const char *maps, int h, int w, int row, int col) {
    int base = row * w + col;
    int next = dist[base] + 1;
    int pushed = 0;
    for (int i = 0; i < 4; ++i) {
        int nv = row + (i == 0) - (i == 1);
        int nh = col + (i == 2) - (i == 3);
        int idx = nv * w + nh;
        if (nv >= 0 && nv < h && nh >= 0 && nh < w && dist[idx] == -1 && maps[idx] != 'X') {
            dist[idx] = next;
            pushed += 1;
        }
    }
    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_frontier4(int *dist, const char *maps, int h, int w, int row, int col)
{
    int base = row * w + col;
    int next = dist[base] + 1;

    const size_t vl = __riscv_vsetvl_e32m4(4);
    const int32_t dv_arr[4] = {1, -1, 0, 0};
    const int32_t dh_arr[4] = {0, 0, 1, -1};

    const vint32m4_t vdv = __riscv_vle32_v_i32m4(dv_arr, vl);
    const vint32m4_t vdh = __riscv_vle32_v_i32m4(dh_arr, vl);

    const vint32m4_t vrow = __riscv_vmv_v_x_i32m4(row, vl);
    const vint32m4_t vcol = __riscv_vmv_v_x_i32m4(col, vl);

    const vint32m4_t vnv = __riscv_vadd_vv_i32m4(vrow, vdv, vl);
    const vint32m4_t vnh = __riscv_vadd_vv_i32m4(vcol, vdh, vl);

    vbool8_t m_in = __riscv_vmsge_vx_i32m4_b8(vnv, 0, vl);
    m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmslt_vx_i32m4_b8(vnv, h, vl), vl);
    m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmsge_vx_i32m4_b8(vnh, 0, vl), vl);
    m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmslt_vx_i32m4_b8(vnh, w, vl), vl);

    const vint32m4_t vidx = __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vnv, w, vl), vnh, vl);
    const vuint32m4_t vidx_u = __riscv_vreinterpret_v_i32m4_u32m4(vidx);
    const vuint32m4_t vidx_bytes = __riscv_vsll_vx_u32m4(vidx_u, 2, vl);

    const vint32m4_t vdist = __riscv_vloxei32_v_i32m4_m(m_in, (const int32_t *)dist, vidx_bytes, vl);
    const vbool8_t m_unvisited = __riscv_vmseq_vx_i32m4_b8(vdist, -1, vl);

    const vint8m1_t vmap = __riscv_vloxei32_v_i8m1_m(m_in, (const int8_t *)maps, vidx_u, vl);
    const vbool8_t m_open = __riscv_vmsne_vx_i8m1_b8(vmap, 'X', vl);

    vbool8_t m_do = __riscv_vmand_mm_b8(m_in, m_unvisited, vl);
    m_do = __riscv_vmand_mm_b8(m_do, m_open, vl);

    __riscv_vsoxei32_v_i32m4_m(m_do, (int32_t *)dist, vidx_bytes, __riscv_vmv_v_x_i32m4(next, vl), vl);
    return (int)__riscv_vcpop_m_b8(m_do, vl);
}
