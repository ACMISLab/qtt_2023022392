/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3869
 * Dataset record id: teacher::codenet_93f0c16136fca3b9_variant_a::grounded_direct_v1
 * sample_id: codenet_93f0c16136fca3b9_variant_a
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
int count_sorted_stride_quadruples(const int *arr, int n, int stride, int target, int *min_gap)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        if (min_gap != 0) {
            *min_gap = -1;
        }
        return 0;
    }

    int count = 0;
    long long best_gap = -1;
    int last = ((n - 1) / stride) * stride;

    for (int i = 0; i <= last; i += stride) {
        int vi = *(arr + i);

        for (int j = i + stride; j <= last; j += stride) {
            int vj = *(arr + j);
            int left = j + stride;
            int right = last;

            while (left < right) {
                long long sum = (long long)vi + vj + *(arr + left) + *(arr + right);
                long long gap = sum - (long long)target;

                if (gap == 0) {
                    count++;
                    best_gap = 0;
                    left += stride;
                    right -= stride;

                    while (left < right && *(arr + left) == *(arr + left - stride)) {
                        left += stride;
                    }
                    while (left < right && *(arr + right) == *(arr + right + stride)) {
                        right -= stride;
                    }
                } else if (gap < 0) {
                    long long abs_gap = -gap;
                    if (best_gap < 0 || abs_gap < best_gap) {
                        best_gap = abs_gap;
                    }
                    left += stride;
                } else {
                    if (best_gap < 0 || gap < best_gap) {
                        best_gap = gap;
                    }
                    right -= stride;
                }
            }
        }
    }

    if (min_gap != 0) {
        if (best_gap < 0) {
            *min_gap = -1;
        } else if (best_gap > 2147483647LL) {
            *min_gap = 2147483647;
        } else {
            *min_gap = (int)best_gap;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_sorted_stride_quadruples(const int *arr, int n, int stride, int target, int *min_gap)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        if (min_gap != 0) {
            *min_gap = -1;
        }
        return 0;
    }

    int count = 0;
    long long best_gap = -1;
    int last = ((n - 1) / stride) * stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i <= last; i += stride) {
        int vi = *(arr + i);

        for (int j = i + stride; j <= last; j += stride) {
            int vj = *(arr + j);
            int left = j + stride;
            int right = last;

            while (left < right) {
                int span = (right - left) / stride;
                if (span <= 0) {
                    break;
                }

                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)span);
                int right_val = *(arr + right);

                vint32m1_t vleft32 = __riscv_vlse32_v_i32m1((const int32_t *)(arr + left), byte_stride, vl);
                vint64m2_t vleft64 = __riscv_vwmul_vx_i64m2(vleft32, 1, vl);

                __riscv_vsetvl_e64m2(vl);
                int64_t base = (int64_t)vi + (int64_t)vj + (int64_t)right_val - (int64_t)target;
                vint64m2_t vgap = __riscv_vadd_vx_i64m2(vleft64, base, vl);
                vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(vgap, 0, vl);
                unsigned long neg_count = __riscv_vcpop_m_b32(neg, vl);

                if (neg_count == vl) {
                    int cur_left = left + ((int)vl - 1) * stride;
                    long long gap = (long long)vi + (long long)vj + (long long)*(arr + cur_left) + (long long)right_val -
                                    (long long)target;
                    long long abs_gap = -gap;
                    if (best_gap < 0 || abs_gap < best_gap) {
                        best_gap = abs_gap;
                    }
                    left += (int)vl * stride;
                    continue;
                }

                if (neg_count > 0) {
                    int cur_left = left + ((int)neg_count - 1) * stride;
                    long long gap = (long long)vi + (long long)vj + (long long)*(arr + cur_left) + (long long)right_val -
                                    (long long)target;
                    long long abs_gap = -gap;
                    if (best_gap < 0 || abs_gap < best_gap) {
                        best_gap = abs_gap;
                    }
                }

                int cur_left = left + (int)neg_count * stride;
                long long gap = (long long)vi + (long long)vj + (long long)*(arr + cur_left) + (long long)right_val - (long long)target;

                if (gap == 0) {
                    count++;
                    best_gap = 0;
                    left = cur_left + stride;
                    right -= stride;

                    while (left < right && *(arr + left) == *(arr + left - stride)) {
                        left += stride;
                    }
                    while (left < right && *(arr + right) == *(arr + right + stride)) {
                        right -= stride;
                    }
                } else {
                    if (best_gap < 0 || gap < best_gap) {
                        best_gap = gap;
                    }
                    left = cur_left;
                    right -= stride;
                }
            }
        }
    }

    if (min_gap != 0) {
        if (best_gap < 0) {
            *min_gap = -1;
        } else if (best_gap > 2147483647LL) {
            *min_gap = 2147483647;
        } else {
            *min_gap = (int)best_gap;
        }
    }

    return count;
}
