/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5638
 * Dataset record id: teacher::codenet_e40f779cb3029369_simple_seed::grounded_direct_v1
 * sample_id: codenet_e40f779cb3029369_simple_seed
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
void push_four_neighbors(const int a[4], const int dy[4], const int dx[4], int out[16]) {
    for (int i = 0; i < 4; ++i) {
        out[i * 4 + 0] = a[0] + dy[i];
        out[i * 4 + 1] = a[1] + dx[i];
        out[i * 4 + 2] = a[2] + 1;
        out[i * 4 + 3] = a[3];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void push_four_neighbors(const int a[4], const int dy[4], const int dx[4], int out[16])
{
    const size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)a, vl);

    const int32_t base_inc[4] = {0, 0, 1, 0};
    const vint32m1_t vinc_base = __riscv_vle32_v_i32m1(base_inc, vl);

    const vuint32m1_t v_id = __riscv_vid_v_u32m1(vl);
    const vbool32_t m_lane0 = __riscv_vmseq_vx_u32m1_b32(v_id, 0, vl);
    const vbool32_t m_lane1 = __riscv_vmseq_vx_u32m1_b32(v_id, 1, vl);

    for (int i = 0; i < 4; ++i) {
        vint32m1_t vinc = vinc_base;
        const vint32m1_t vdy = __riscv_vmv_v_x_i32m1((int32_t)dy[i], vl);
        const vint32m1_t vdx = __riscv_vmv_v_x_i32m1((int32_t)dx[i], vl);
        vinc = __riscv_vmerge_vvm_i32m1(vinc, vdy, m_lane0, vl);
        vinc = __riscv_vmerge_vvm_i32m1(vinc, vdx, m_lane1, vl);

        const vint32m1_t vout = __riscv_vadd_vv_i32m1(va, vinc, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + (i * 4)), vout, vl);
    }
}
