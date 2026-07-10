/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1098
 * Dataset record id: teacher::codenet_270c54ddd390615f_variant_a::grounded_direct_v1
 * sample_id: codenet_270c54ddd390615f_variant_a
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
int stride_filter_topk_sum(const int *arr, int n, int stride, int threshold, int *topk, int k)
{
    if (arr == 0 || topk == 0 || n <= 0 || k <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    int count = 0;
    int accepted_sum = 0;

    while (i < n) {
        int v = arr[i];

        if (v >= threshold) {
            if (((i / stride) % 2) == 1) {
                v -= threshold / 3;
            }

            if (count < k) {
                int j = count - 1;
                while (j >= 0 && topk[j] < v) {
                    topk[j + 1] = topk[j];
                    j--;
                }
                topk[j + 1] = v;
                count++;
            } else if (v > topk[k - 1]) {
                int j = k - 2;
                while (j >= 0 && topk[j] < v) {
                    topk[j + 1] = topk[j];
                    j--;
                }
                topk[j + 1] = v;
            }

            accepted_sum += v;
        }

        i += stride;
    }

    while (count < k) {
        topk[count] = threshold - 1;
        count++;
    }

    return accepted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_topk_sum(const int *arr, int n, int stride, int threshold, int *topk, int k)
{
    if (arr == 0 || topk == 0 || n <= 0 || k <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int dec = threshold / 3;
    int count = 0;
    int accepted_sum = 0;

    int step = 0;
    for (int i = 0; i < n; i += stride, ++step) {
        int v = arr[i];
        if (v < threshold) {
            continue;
        }

        if (step & 1) {
            v -= dec;
        }

        accepted_sum += v;

        if (count < k) {
            int lo = 0;
            int hi = count;
            while (lo < hi) {
                int mid = lo + ((hi - lo) >> 1);
                if (topk[mid] < v) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            int pos = lo;

            for (int j = count - 1; j >= pos; ) {
                int remaining = j - pos + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                int chunk = (int)vl;
                int src = j - chunk + 1;
                vint32m1_t vt =
                    __riscv_vle32_v_i32m1((const int32_t *)(topk + src), vl);
                __riscv_vse32_v_i32m1((int32_t *)(topk + src + 1), vt, vl);
                j -= chunk;
            }

            topk[pos] = v;
            ++count;
        } else if (v > topk[k - 1]) {
            int lo = 0;
            int hi = k;
            while (lo < hi) {
                int mid = lo + ((hi - lo) >> 1);
                if (topk[mid] < v) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            int pos = lo;

            for (int j = k - 2; j >= pos; ) {
                int remaining = j - pos + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                int chunk = (int)vl;
                int src = j - chunk + 1;
                vint32m1_t vt =
                    __riscv_vle32_v_i32m1((const int32_t *)(topk + src), vl);
                __riscv_vse32_v_i32m1((int32_t *)(topk + src + 1), vt, vl);
                j -= chunk;
            }
            topk[pos] = v;
        }
    }

    if (count < k) {
        const int fill = threshold - 1;
        int remaining = k - count;
        int32_t *p = (int32_t *)(topk + count);
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)fill, vl);
            __riscv_vse32_v_i32m1(p, vfill, vl);
            p += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
    }

    return accepted_sum;
}
