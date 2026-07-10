/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5419
 * Dataset record id: teacher::codenet_d7cdf4164bb7f7e8_variant_a::grounded_direct_v1
 * sample_id: codenet_d7cdf4164bb7f7e8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int pivot_partition_stride_reduce(int *a, int n, int pivot, int stride, long long *score_out) {
    if (a == 0 || score_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int left = 0;
    int right = n - 1;
    long long score = 0;

    while (left <= right) {
        while (left <= right && a[left] <= pivot) {
            if ((left % stride) == 0) {
                score += (long long)a[left];
            }
            left++;
        }

        while (left <= right && a[right] > pivot) {
            if (((n - 1 - right) % stride) == 0) {
                score -= (long long)a[right];
            }
            right--;
        }

        if (left <= right) {
            int tmp = a[left];
            a[left] = a[right];
            a[right] = tmp;

            if ((left % stride) == 0) {
                score += (long long)a[left];
            }
            if (((n - 1 - right) % stride) == 0) {
                score -= (long long)a[right];
            }

            left++;
            right--;
        }
    }

    int idx = 0;
    while (idx < n) {
        int v = a[idx];
        if (v >= pivot) {
            score += (long long)(v - pivot);
        } else {
            score -= (long long)(pivot - v);
        }
        idx += stride;
    }

    *score_out = score;
    return left;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pivot_partition_stride_reduce(int *a, int n, int pivot, int stride, long long *score_out)
{
    if (a == 0 || score_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int left = 0;
    int right = n - 1;
    long long score = 0;

    while (left <= right) {
        while (left <= right && a[left] <= pivot) {
            if ((left % stride) == 0) {
                score += (long long)a[left];
            }
            left++;
        }

        while (left <= right && a[right] > pivot) {
            if (((n - 1 - right) % stride) == 0) {
                score -= (long long)a[right];
            }
            right--;
        }

        if (left <= right) {
            int tmp = a[left];
            a[left] = a[right];
            a[right] = tmp;

            if ((left % stride) == 0) {
                score += (long long)a[left];
            }
            if (((n - 1 - right) % stride) == 0) {
                score -= (long long)a[right];
            }

            left++;
            right--;
        }
    }

    const size_t n_u = (size_t)n;
    const size_t stride_u = (size_t)stride;
    const size_t total = (n_u + stride_u - 1u) / stride_u;
    const size_t vlmax = __riscv_vsetvl_e32m1(total);

    const long stride_bytes = (long)stride * (long)sizeof(int);
    const int *p = a;
    size_t processed = 0;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    for (; processed + vlmax <= total; processed += vlmax) {
        vint32m1_t va = __riscv_vlse32_v_i32m1(p, stride_bytes, vlmax);
        vint64m2_t vdiff = __riscv_vwsub_vx_i64m2(va, pivot, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, vdiff, vlmax);
        p += vlmax * stride;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t part[1];
    __riscv_vse64_v_i64m1(part, vred, 1);
    score += (long long)part[0];

    for (; processed < total; ++processed) {
        score += (long long)(*p - pivot);
        p += stride;
    }

    *score_out = score;
    return left;
}
