/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5424
 * Dataset record id: teacher::codenet_d7e86d36c6370ca0_variant_a::grounded_direct_v1
 * sample_id: codenet_d7e86d36c6370ca0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long backtrack_stride_delta_sum(const int *a, int n, int stride, int *link) {
    if (!a || !link || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int i = 0;
    while (i < n) {
        link[i] = -1;
        i++;
    }

    long long sum = 0;
    i = 0;
    while (i < n) {
        int idx = i * stride;
        int p = i - 1;

        while (p >= 0 && a[p * stride] <= a[idx]) {
            p = link[p];
        }

        link[i] = p;
        if (p >= 0) {
            sum += (long long)(a[idx] - a[p * stride]);
        } else {
            sum += (long long)a[idx];
        }

        i++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long backtrack_stride_delta_sum(const int *a, int n, int stride, int *link)
{
    if (!a || !link || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(link + i, __riscv_vmv_v_x_i32m1(-1, vl), vl);
        i += (int)vl;
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int ai = a[idx];
        int p = i - 1;

        while (p >= 0 && a[p * stride] <= ai) {
            p = link[p];
        }

        link[i] = p;
        if (p >= 0) {
            sum += (long long)(ai - a[p * stride]);
        } else {
            sum += (long long)ai;
        }
    }

    return sum;
}
