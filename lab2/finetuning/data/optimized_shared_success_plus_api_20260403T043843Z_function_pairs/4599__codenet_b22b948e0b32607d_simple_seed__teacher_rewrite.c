/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4599
 * Dataset record id: teacher::codenet_b22b948e0b32607d_simple_seed::grounded_direct_v1
 * sample_id: codenet_b22b948e0b32607d_simple_seed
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
int column_majority_sum(const int *a, int r, int c) {
    int sum = 0;
    for (int i = 0; i < c; ++i) {
        int balance = 0;
        for (int j = 0; j < r; ++j) {
            balance += (*(a + j * c + i) == 1) ? 1 : -1;
        }
        if (balance < 0) {
            balance = -balance;
        }
        sum += (r + balance) / 2;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *a, int r, int c)
{
    if (c <= 0) {
        return 0;
    }
    if (r < 0) {
        return c * (r / 2);
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t bal = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vpos1 = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *row = (const int32_t *)(a + (ptrdiff_t)j * (ptrdiff_t)c + i);
            vint32m1_t va = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(va, 1, vl);
            vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vneg1, vpos1, m1, vl);
            bal = __riscv_vadd_vv_i32m1(bal, vdelta, vl);
        }

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(bal, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(bal, vl);
        vint32m1_t absbal = __riscv_vmerge_vvm_i32m1(bal, vneg, mneg, vl);
        vint32m1_t tmp = __riscv_vadd_vx_i32m1(absbal, r, vl);
        vint32m1_t half = __riscv_vsra_vx_i32m1(tmp, 1, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, half, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vout = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vout);
}
