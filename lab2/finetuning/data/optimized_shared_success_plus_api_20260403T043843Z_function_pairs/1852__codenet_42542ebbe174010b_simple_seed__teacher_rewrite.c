/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1852
 * Dataset record id: teacher::codenet_42542ebbe174010b_simple_seed::grounded_direct_v1
 * sample_id: codenet_42542ebbe174010b_simple_seed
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
int select_and_clear_multiples(int *nums, int n, int *res) {
    int count = 0;
    for (int i = 2; i < n; ++i) {
        if (nums[i]) {
            res[count++] = i;
            for (int k = i; k < n; k += i) {
                nums[k] = 0;
            }
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_and_clear_multiples(int *nums, int n, int *res)
{
    int count = 0;
    if (n <= 2) return 0;

    for (int i = 2; i < n; ++i) {
        if (nums[i]) {
            res[count++] = i;

            int maxmul = (n - 1) / i; /* k = i * m, m in [1..maxmul] */
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            int m = 1;

            while (m <= maxmul) {
                size_t avl = (size_t)(maxmul - m + 1);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                int32_t *base = (int32_t *)(nums + (size_t)i * (size_t)m);
                __riscv_vsse32_v_i32m1(base, stride_bytes, vzero, vl);

                m += (int)vl;
            }
        }
    }

    return count;
}
