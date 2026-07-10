/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1955
 * Dataset record id: teacher::codenet_46acb3090b9830bc_simple_seed::grounded_direct_v1
 * sample_id: codenet_46acb3090b9830bc_simple_seed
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
int relax_four_neighbors(const int *field, int *memo, int cols, int ax, int ay, int time)
{
    int updated = 0;
    int next_time = time + 1;
    for (int i = 0; i < 4; ++i) {
        int nex = ax + (i == 0) - (i == 1);
        int ney = ay + (i == 2) - (i == 3);
        int idx = ney * cols + nex;
        if (!field[idx] && memo[idx] > next_time) {
            memo[idx] = next_time;
            ++updated;
        }
    }
    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_four_neighbors(const int *field, int *memo, int cols, int ax, int ay, int time)
{
    const int next_time = time + 1;
    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };

    size_t vl = __riscv_vsetvl_e32m1(4);

    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx, vl);
    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy, vl);

    vint32m1_t vax = __riscv_vmv_v_x_i32m1((int32_t)ax, vl);
    vint32m1_t vay = __riscv_vmv_v_x_i32m1((int32_t)ay, vl);

    vint32m1_t vnex = __riscv_vadd_vv_i32m1(vax, vdx, vl);
    vint32m1_t vney = __riscv_vadd_vv_i32m1(vay, vdy, vl);
    vint32m1_t vidx = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vney, cols, vl), vnex, vl);

    vuint32m1_t voff = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
    voff = __riscv_vmul_vx_u32m1(voff, (uint32_t)sizeof(int32_t), vl);

    vint32m1_t vfield = __riscv_vluxei32_v_i32m1((const int32_t *)field, voff, vl);
    vint32m1_t vmemo = __riscv_vluxei32_v_i32m1((const int32_t *)memo, voff, vl);

    vbool32_t m_field0 = __riscv_vmseq_vx_i32m1_b32(vfield, 0, vl);
    vbool32_t m_memo_gt = __riscv_vmsgt_vx_i32m1_b32(vmemo, next_time, vl);
    vbool32_t m_upd = __riscv_vmand_mm_b32(m_field0, m_memo_gt, vl);

    vint32m1_t vnext = __riscv_vmv_v_x_i32m1((int32_t)next_time, vl);
    __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)memo, voff, vnext, vl);

    return (int)__riscv_vcpop_m_b32(m_upd, vl);
}
