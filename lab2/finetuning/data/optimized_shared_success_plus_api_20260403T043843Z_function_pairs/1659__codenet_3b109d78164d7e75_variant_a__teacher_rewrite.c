/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1659
 * Dataset record id: teacher::codenet_3b109d78164d7e75_variant_a::grounded_direct_v1
 * sample_id: codenet_3b109d78164d7e75_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int reverse_prefix_inplace(int *arr, int n, int i)
{
    int temp;
    int start = 0;
    if (arr == 0 || n <= 0 || i < 0) return -1;
    if (i >= n) i = n - 1;
    while (start < i)
    {
        temp = arr[start];
        arr[start] = arr[i];
        arr[i] = temp;
        start++;
        i--;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_prefix_inplace(int *arr, int n, int i)
{
    if (arr == 0 || n <= 0 || i < 0) {
        return -1;
    }
    if (i >= n) {
        i = n - 1;
    }

    int l = 0;
    int r = i;
    const __PTRDIFF_TYPE__ stride = -(__PTRDIFF_TYPE__)sizeof(int);

    while (l < r) {
        int pairs = (r - l + 1) / 2;
        __SIZE_TYPE__ vl = (__SIZE_TYPE__)__riscv_vsetvl_e32m1((__SIZE_TYPE__)pairs);

        vint32m1_t vleft = __riscv_vle32_v_i32m1(arr + l, vl);
        vint32m1_t vright = __riscv_vlse32_v_i32m1(arr + r, stride, vl);

        __riscv_vse32_v_i32m1(arr + l, vright, vl);
        __riscv_vsse32_v_i32m1(arr + r, stride, vleft, vl);

        l += (int)vl;
        r -= (int)vl;
    }

    return 0;
}
