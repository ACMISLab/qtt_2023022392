/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3670
 * Dataset record id: teacher::codenet_8ca1bb773fc52d25_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ca1bb773fc52d25_simple_seed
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
int collapse_row6(int row[restrict static 6], int *restrict did)
{
    int ans = 0;
    int val = -1, sum = 0;
    int j;
    for (j = 1; j <= 5; ++j) {
        if (row[j] != row[j - 1]) {
            if (sum >= 3 && val != -1) {
                for (int k = j - 1; k >= j - sum; --k) row[k] = -1;
                ans += val * sum;
                *did = 1;
            }
            val = row[j];
            sum = 1;
        } else {
            sum++;
        }
    }
    if (sum >= 3 && val != -1) {
        for (int k = j - 1; k >= j - sum; --k) row[k] = -1;
        ans += val * sum;
        *did = 1;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collapse_row6(int row[restrict static 6], int *restrict did)
{
    int ans = 0;
    int val = -1, sum = 0;
    int j;

    for (j = 1; j <= 5; ++j) {
        if (row[j] != row[j - 1]) {
            if (sum >= 3 && val != -1) {
                const int start = j - sum;
                const size_t vl = __riscv_vsetvl_e32m1((size_t)sum);
                const vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row + start), vneg1, vl);
                ans += val * sum;
                *did = 1;
            }
            val = row[j];
            sum = 1;
        } else {
            sum++;
        }
    }

    if (sum >= 3 && val != -1) {
        const int start = j - sum;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)sum);
        const vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row + start), vneg1, vl);
        ans += val * sum;
        *did = 1;
    }

    return ans;
}
