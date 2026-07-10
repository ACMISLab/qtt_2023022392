/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2785
 * Dataset record id: teacher::codenet_6694925584c9f4f0_simple_seed::grounded_direct_v1
 * sample_id: codenet_6694925584c9f4f0_simple_seed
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
int update_best_column_votes(const int *a, int r, int c, int ans) {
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
    if (sum > ans) {
        ans = sum;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_best_column_votes(const int *a, int r, int c, int ans)
{
    int sum = 0;

    if (c <= 0) {
        if (sum > ans) ans = sum;
        return ans;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vbal = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *row = (const int32_t *)(a + (size_t)j * (size_t)c + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

            vint32m1_t vdelta = __riscv_vmv_v_x_i32m1(-1, vl);
            vdelta = __riscv_vmerge_vxm_i32m1(vdelta, 1, meq, vl);
            vbal = __riscv_vadd_vv_i32m1(vbal, vdelta, vl);
        }

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vbal, 0, vl);
        vint32m1_t vzero_bal = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero_bal, vbal, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vbal, vneg, mneg, vl);

        vint32m1_t vtmp = __riscv_vadd_vx_i32m1(vabs, r, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vtmp, 1, vl);
        vbool32_t mtneg = __riscv_vmslt_vx_i32m1_b32(vtmp, 0, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vtmp, 1, vl);
        vbool32_t mtodd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        vbool32_t mcorr = __riscv_vmand_mm_b32(mtneg, mtodd, vl);
        vint32m1_t vhalf_p1 = __riscv_vadd_vx_i32m1(vhalf, 1, vl);
        vhalf = __riscv_vmerge_vvm_i32m1(vhalf, vhalf_p1, mcorr, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vhalf, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    if (sum > ans) ans = sum;
    return ans;
}
