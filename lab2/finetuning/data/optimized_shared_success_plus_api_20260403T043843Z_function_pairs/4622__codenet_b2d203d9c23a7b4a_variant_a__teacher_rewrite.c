/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4622
 * Dataset record id: teacher::codenet_b2d203d9c23a7b4a_variant_a::grounded_direct_v1
 * sample_id: codenet_b2d203d9c23a7b4a_variant_a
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
void cocktail_shaker_sort_scalar(int *a, int n)
{
    int p, i;
    for (p = 1; p <= n / 2; p++)
    {
        for (i = p - 1; i < n - p; i++)
        {
            if (a[i] > a[i + 1])
            {
                int tmp = a[i];
                a[i] = a[i + 1];
                a[i + 1] = tmp;
            }
        }
        for (i = n - p - 1; i >= p; i--)
        {
            if (a[i] < a[i - 1])
            {
                int tmp = a[i];
                a[i] = a[i - 1];
                a[i - 1] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cocktail_shaker_sort_scalar(int *a, int n)
{
    if (n <= 1)
        return;

    /* Odd-even transposition sort with RVV pairwise compare-exchange. */
    for (int pass = 0; pass < n; pass++)
    {
        int start = pass & 1;
        int last = n - 2;
        if (start > last)
            continue;

        int remaining_pairs = ((last - start) >> 1) + 1;
        int idx = start;
        while (remaining_pairs > 0)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_pairs);
            vint32m1x2_t ab = __riscv_vlseg2e32_v_i32m1x2((const int *)(a + idx), vl);

            vint32m1_t vmin = __riscv_vmin_vv_i32m1(ab.__val[0], ab.__val[1], vl);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(ab.__val[0], ab.__val[1], vl);
            ab.__val[0] = vmin;
            ab.__val[1] = vmax;

            __riscv_vsseg2e32_v_i32m1x2(a + idx, ab, vl);

            remaining_pairs -= (int)vl;
            idx += (int)(vl * 2);
        }
    }
}
