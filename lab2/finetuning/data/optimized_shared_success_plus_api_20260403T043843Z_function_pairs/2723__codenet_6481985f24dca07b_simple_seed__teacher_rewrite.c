/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2723
 * Dataset record id: teacher::codenet_6481985f24dca07b_simple_seed::grounded_direct_v1
 * sample_id: codenet_6481985f24dca07b_simple_seed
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
int yoko(int rows, int cols, int *dp) {
    int changed = 0;
    for (int e = 0; e < cols; e++) {
        int ddf = 0;
        for (int g = 0; g < rows; g++) {
            ddf += (dp[g * cols + e] == 1);
        }
        if (ddf > rows / 2) {
            for (int g = 0; g < rows; g++) {
                int idx = g * cols + e;
                changed += (dp[idx] != 1);
                dp[idx] = 1;
            }
        }
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int yoko(int rows, int cols, int *dp)
{
    if (rows <= 0 || cols <= 0) return 0;

    const int half = rows / 2;
    int changed = 0;
    int32_t *dp32 = (int32_t *)(void *)dp;
    int e = 0;

    while (e < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - e));
        const size_t col_off = (size_t)e;

        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t cnt = zero;

        for (int g = 0; g < rows; g++) {
            const int32_t *row = dp32 + (size_t)g * (size_t)cols + col_off;
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t eq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zero, 1, eq1, vl);
            cnt = __riscv_vadd_vv_i32m1(cnt, inc, vl);
        }

        vbool32_t maj = __riscv_vmsgt_vx_i32m1_b32(cnt, half, vl);

        if (__riscv_vcpop_m_b32(maj, vl) != 0) {
            vint32m1_t chg = zero;
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);

            for (int g = 0; g < rows; g++) {
                int32_t *row = dp32 + (size_t)g * (size_t)cols + col_off;
                vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
                vbool32_t not1 = __riscv_vmsne_vx_i32m1_b32(v, 1, vl);
                vbool32_t chgmask = __riscv_vmand_mm_b32(maj, not1, vl);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zero, 1, chgmask, vl);
                chg = __riscv_vadd_vv_i32m1(chg, inc, vl);
                __riscv_vse32_v_i32m1_m(maj, row, ones, vl);
            }

            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(chg, zero, vl);
            changed += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
        }

        e += (int)vl;
    }

    return changed;
}
