/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0618
 * Dataset record id: teacher::codenet_00f4c8a74a902f5e_simple_seed::grounded_direct_v1
 * sample_id: codenet_00f4c8a74a902f5e_simple_seed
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
int majority_count_sum(const int *table, int rows, int cols) {
    int total = 0;
    for (int col = 0; col < cols; ++col) {
        int balance = 0;
        for (int row = 0; row < rows; ++row) {
            balance += table[row * cols + col] ? 1 : -1;
        }
        if (balance < 0) balance = -balance;
        total += (rows + balance) / 2;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int majority_count_sum(const int *table, int rows, int cols)
{
    int total = 0;

    if (cols <= 0) return 0;
    if (rows <= 0) {
        for (int col = 0; col < cols; ++col) {
            int balance = 0;
            for (int row = 0; row < rows; ++row) {
                balance += table[row * cols + col] ? 1 : -1;
            }
            if (balance < 0) balance = -balance;
            total += (rows + balance) / 2;
        }
        return total;
    }

    for (int col0 = 0; col0 < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - col0));
        vint32m1_t vbal = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = 0; row < rows; ++row) {
            const int32_t *base = (const int32_t *)(table + (size_t)row * (size_t)cols + (size_t)col0);
            vint32m1_t vx = __riscv_vle32_v_i32m1(base, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vtmp = __riscv_vmv_v_x_i32m1(-1, vl);
            vtmp = __riscv_vmerge_vxm_i32m1(vtmp, 1, m_nz, vl);
            vbal = __riscv_vadd_vv_i32m1(vbal, vtmp, vl);
        }

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vbal, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vbal, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vbal, vneg, m_neg, vl);

        vint32m1_t vcnt = __riscv_vadd_vx_i32m1(vabs, rows, vl);
        vcnt = __riscv_vsra_vx_i32m1(vcnt, 1, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vsum);

        col0 += (int)vl;
    }

    return total;
}
