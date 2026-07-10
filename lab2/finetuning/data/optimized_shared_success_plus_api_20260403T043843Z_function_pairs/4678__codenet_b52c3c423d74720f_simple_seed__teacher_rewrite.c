/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4678
 * Dataset record id: teacher::codenet_b52c3c423d74720f_simple_seed::grounded_direct_v1
 * sample_id: codenet_b52c3c423d74720f_simple_seed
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
int consume_run_row(int *restrict row, int *restrict x, int right, int res)
{
    if (right - *x + 1 >= 3) {
        for (int i = *x; i <= right; ++i) {
            res += row[i];
            row[i] = -1;
        }
        *x = right;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int consume_run_row(int *restrict row, int *restrict x, int right, int res)
{
    int start = *x;
    int n = right - start + 1;
    if (n >= 3) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = start;
        int remaining = n;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);

            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + i), vneg1, vl);

            i += (int)vl;
            remaining -= (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        res += (int)__riscv_vmv_x_s_i32m1_i32(vred);

        *x = right;
    }
    return res;
}
