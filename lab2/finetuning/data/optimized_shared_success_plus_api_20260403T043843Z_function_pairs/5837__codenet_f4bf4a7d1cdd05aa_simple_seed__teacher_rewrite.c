/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5837
 * Dataset record id: teacher::codenet_f4bf4a7d1cdd05aa_simple_seed::grounded_direct_v1
 * sample_id: codenet_f4bf4a7d1cdd05aa_simple_seed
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
void compute_day_values(const int *y, const int *m, const int *d, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int before = m[i] - 1;
        int normal = ((before + 1) / 2) * 20 + (before / 2) * 19 + d[i];
        int special = before * 20 + d[i];
        out[i] = (y[i] % 3 == 0) ? special : normal;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_day_values(const int *y, const int *m, const int *d, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);

        vint32m1_t vbefore = __riscv_vsub_vx_i32m1(vm, 1, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vbefore_lsb = __riscv_vand_vx_i32m1(vbefore, 1, vl);
        vbool32_t vbefore_neg = __riscv_vmslt_vx_i32m1_b32(vbefore, 0, vl);
        vint32m1_t vbefore_corr = __riscv_vmerge_vvm_i32m1(vzero, vbefore_lsb, vbefore_neg, vl);
        vint32m1_t vhalf0 = __riscv_vadd_vv_i32m1(__riscv_vsra_vx_i32m1(vbefore, 1, vl), vbefore_corr, vl);

        vint32m1_t vbefore_p1 = __riscv_vadd_vx_i32m1(vbefore, 1, vl);
        vint32m1_t vbefore_p1_lsb = __riscv_vand_vx_i32m1(vbefore_p1, 1, vl);
        vbool32_t vbefore_p1_neg = __riscv_vmslt_vx_i32m1_b32(vbefore_p1, 0, vl);
        vint32m1_t vbefore_p1_corr = __riscv_vmerge_vvm_i32m1(vzero, vbefore_p1_lsb, vbefore_p1_neg, vl);
        vint32m1_t vhalf1 =
            __riscv_vadd_vv_i32m1(__riscv_vsra_vx_i32m1(vbefore_p1, 1, vl), vbefore_p1_corr, vl);

        vint32m1_t vnormal = __riscv_vadd_vv_i32m1(
            __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vhalf1, 20, vl), __riscv_vmul_vx_i32m1(vhalf0, 19, vl), vl),
            vd,
            vl
        );

        vint32m1_t vspecial = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vbefore, 20, vl), vd, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t mask = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vnormal, vspecial, mask, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}
