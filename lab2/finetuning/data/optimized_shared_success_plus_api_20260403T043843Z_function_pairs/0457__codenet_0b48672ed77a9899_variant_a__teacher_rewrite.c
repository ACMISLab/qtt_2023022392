/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0457
 * Dataset record id: teacher::codenet_0b48672ed77a9899_variant_a::grounded_direct_v1
 * sample_id: codenet_0b48672ed77a9899_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_stride_subset_hits(const int *arr, int n, int k, int target, int stride, int *hit_count) {
    int indices[64];
    int matches = 0;

    if (arr == 0 || hit_count == 0 || n <= 0 || k <= 0 || k > n || stride <= 0 || k > 64) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        hit_count[i] = 0;
    }

    for (int i = 0; i < k; ++i) {
        indices[i] = i;
    }

    while (1) {
        int sum = 0;
        for (int j = 0; j < k; ++j) {
            sum += *(arr + indices[j] * stride);
        }

        if (sum == target) {
            ++matches;
            for (int j = 0; j < k; ++j) {
                hit_count[indices[j]] += 1;
            }
        }

        int pivot = k - 1;
        for (; pivot >= 0; --pivot) {
            int limit = n - k + pivot;
            if (indices[pivot] < limit) {
                indices[pivot] += 1;
                for (int t = pivot + 1; t < k; ++t) {
                    indices[t] = indices[t - 1] + 1;
                }
                break;
            }
        }

        if (pivot < 0) {
            break;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_subset_hits(const int *arr, int n, int k, int target, int stride, int *hit_count)
{
    int indices[64];
    int matches = 0;

    if (arr == 0 || hit_count == 0 || n <= 0 || k <= 0 || k > n || stride <= 0 || k > 64) {
        return 0;
    }

    for (int i = 0; i < n;) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hit_count + i, vzero, vl);
        i += (int)vl;
    }

    for (int i = 0; i < k; ++i) {
        indices[i] = i;
    }

    int sum = 0;
    for (int j = 0; j < k; ++j) {
        long long off = (long long)indices[j] * (long long)stride;
        sum += arr[off];
    }

    while (1) {
        if (sum == target) {
            ++matches;
            for (int j = 0; j < k; ++j) {
                hit_count[indices[j]] += 1;
            }
        }

        int pivot = k - 1;
        for (; pivot >= 0; --pivot) {
            int limit = n - k + pivot;
            if (indices[pivot] < limit) {
                for (int t = pivot; t < k; ++t) {
                    long long off = (long long)indices[t] * (long long)stride;
                    sum -= arr[off];
                }
                indices[pivot] += 1;
                for (int t = pivot + 1; t < k; ++t) {
                    indices[t] = indices[t - 1] + 1;
                }
                for (int t = pivot; t < k; ++t) {
                    long long off = (long long)indices[t] * (long long)stride;
                    sum += arr[off];
                }
                break;
            }
        }

        if (pivot < 0) {
            break;
        }
    }

    return matches;
}
