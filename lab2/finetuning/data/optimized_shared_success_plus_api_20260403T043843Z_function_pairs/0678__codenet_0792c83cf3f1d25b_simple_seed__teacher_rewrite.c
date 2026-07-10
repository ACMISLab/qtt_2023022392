/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0678
 * Dataset record id: teacher::codenet_0792c83cf3f1d25b_simple_seed::grounded_direct_v1
 * sample_id: codenet_0792c83cf3f1d25b_simple_seed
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
int update_sum_if_all_rows_match(int ans, int r, int c, const int *a, int sum)
{
    if (ans != r) {
        return sum;
    }
    int result = 0;
    for (int j = 0; j < c; ++j) {
        int balance = 0;
        for (int i = 0; i < r; ++i) {
            balance += a[i * c + j] ? 1 : -1;
        }
        result += (balance >= 0) ? (r + balance) / 2 : (r - balance) / 2;
    }
    return (result > sum) ? result : sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_sum_if_all_rows_match(int ans, int r, int c, const int *a, int sum)
{
    if (ans != r) {
        return sum;
    }

    int32_t counts[c];
    {
        int32_t *p = counts;
        size_t n = (size_t)c;
        while (n) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, vz, vl);
            p += vl;
            n -= vl;
        }
    }

    for (int i = 0; i < r; ++i) {
        const int32_t *row = (const int32_t *)(a + (size_t)i * (size_t)c);
        int32_t *p = counts;
        size_t n = (size_t)c;
        while (n) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t va = __riscv_vle32_v_i32m1(row, vl);
            vint32m1_t vc = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
            vc = __riscv_vadd_vx_i32m1_m(m, vc, 1, vl);
            __riscv_vse32_v_i32m1(p, vc, vl);
            row += vl;
            p += vl;
            n -= vl;
        }
    }

    int result = 0;
    for (int j = 0; j < c; ++j) {
        int ones = (int)counts[j];
        int zeros = r - ones;
        result += (ones >= zeros) ? ones : zeros;
    }

    return (result > sum) ? result : sum;
}
