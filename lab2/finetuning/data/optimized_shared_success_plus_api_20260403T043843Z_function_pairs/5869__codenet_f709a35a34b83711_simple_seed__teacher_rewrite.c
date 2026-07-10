/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5869
 * Dataset record id: teacher::codenet_f709a35a34b83711_simple_seed::grounded_direct_v1
 * sample_id: codenet_f709a35a34b83711_simple_seed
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
void compute_day_from_years(const int *Y, int D, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int y = Y[i];
        int span = (y < 1000) ? (1000 - y) : 0;
        int ceil_div3 = (y > 0) ? ((y + 2) / 3) : (y / 3);
        int multiples = (y <= 999) ? (334 - ceil_div3) : 0;
        out[i] = 1 + 195 * span + 5 * multiples - D;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_day_from_years(const int *Y, int D, int *out, int n)
{
    int i = 0;
    const int32_t one_minus_D = (int32_t)(1 - D);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *y_ptr = (const int32_t *)(Y + i);
        vint32m1_t vy = __riscv_vle32_v_i32m1(y_ptr, vl);

        vbool32_t m_lt1000 = __riscv_vmslt_vx_i32m1_b32(vy, 1000, vl);
        vbool32_t m_gt0 = __riscv_vmsgt_vx_i32m1_b32(vy, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t v1000 = __riscv_vmv_v_x_i32m1(1000, vl);
        vint32m1_t vspan_raw = __riscv_vsub_vv_i32m1(v1000, vy, vl);
        vint32m1_t vspan = __riscv_vmerge_vvm_i32m1(vzero, vspan_raw, m_lt1000, vl);

        vint32m1_t vy_plus2 = __riscv_vadd_vx_i32m1(vy, 2, vl);
        vint32m1_t q_pos = __riscv_vdiv_vx_i32m1(vy_plus2, 3, vl);
        vint32m1_t q_nonpos = __riscv_vdiv_vx_i32m1(vy, 3, vl);
        vint32m1_t vceil = __riscv_vmerge_vvm_i32m1(q_nonpos, q_pos, m_gt0, vl);

        vint32m1_t v334 = __riscv_vmv_v_x_i32m1(334, vl);
        vint32m1_t vmult_raw = __riscv_vsub_vv_i32m1(v334, vceil, vl);
        vint32m1_t vmult = __riscv_vmerge_vvm_i32m1(vzero, vmult_raw, m_lt1000, vl);

        vint32m1_t vout = __riscv_vmul_vx_i32m1(vspan, 195, vl);
        vint32m1_t vm = __riscv_vmul_vx_i32m1(vmult, 5, vl);
        vout = __riscv_vadd_vv_i32m1(vout, vm, vl);
        vout = __riscv_vadd_vx_i32m1(vout, one_minus_D, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        i += (int)vl;
    }
}
