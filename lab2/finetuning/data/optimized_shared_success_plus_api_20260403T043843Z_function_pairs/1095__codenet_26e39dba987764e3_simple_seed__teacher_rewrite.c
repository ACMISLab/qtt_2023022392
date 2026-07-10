/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1095
 * Dataset record id: teacher::codenet_26e39dba987764e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_26e39dba987764e3_simple_seed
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
int count_days_simple(const int *y, const int *m, int n, int Y, int M, int D) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        int ubd = 31;
        if (y[i] % 3 == 0) ubd = 20;
        if (y[i] == Y && m[i] == M) ubd = D - 1;
        if (ubd > 0) res += ubd;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_days_simple(const int *y, const int *m, int n, int Y, int M, int D)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t m_mod0 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);

        vint32m1_t vubd = __riscv_vmv_v_x_i32m1(31, vl);
        vint32m1_t v20 = __riscv_vmv_v_x_i32m1(20, vl);
        vubd = __riscv_vmerge_vvm_i32m1(vubd, v20, m_mod0, vl);

        vint32m1_t dy = __riscv_vxor_vx_i32m1(vy, Y, vl);
        vint32m1_t dm = __riscv_vxor_vx_i32m1(vm, M, vl);
        vint32m1_t dor = __riscv_vor_vv_i32m1(dy, dm, vl);
        vbool32_t m_y_m = __riscv_vmseq_vx_i32m1_b32(dor, 0, vl);

        vint32m1_t vdm1 = __riscv_vmv_v_x_i32m1(D - 1, vl);
        vubd = __riscv_vmerge_vvm_i32m1(vubd, vdm1, m_y_m, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vubd, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vubd, m_pos, vl);

        vint64m2_t vadd64 = __riscv_vsext_vf2_i64m2(vadd, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vadd64, vl);

        i += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t sum = __riscv_vmv_x_s_i64m1_i64(vsum);
    return (int)sum;
}
