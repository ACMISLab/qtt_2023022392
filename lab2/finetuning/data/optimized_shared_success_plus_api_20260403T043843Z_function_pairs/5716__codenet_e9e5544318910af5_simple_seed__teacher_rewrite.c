/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5716
 * Dataset record id: teacher::codenet_e9e5544318910af5_simple_seed::grounded_direct_v1
 * sample_id: codenet_e9e5544318910af5_simple_seed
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
int mark_segment_and_score(int *arr, int n, int start, int cnt)
{
    if (start < 0 || start >= n || cnt <= 0)
    {
        return 0;
    }
    int end = start + cnt;
    if (end > n)
    {
        end = n;
    }
    int ans = arr[start] * (end - start);
    for (int i = start; i < end; ++i)
    {
        arr[i] = -1;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_segment_and_score(int *arr, int n, int start, int cnt)
{
    if (start < 0 || start >= n || cnt <= 0)
    {
        return 0;
    }

    int end = start + cnt;
    if (end > n)
    {
        end = n;
    }

    int len = end - start;
    int ans = arr[start] * len;

    int i = start;
    while (i < end)
    {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(end - i));
        vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(arr + i), vneg1, vl);
        i += (int)vl;
    }

    return ans;
}
