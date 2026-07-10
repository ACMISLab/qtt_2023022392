/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1958
 * Dataset record id: teacher::codenet_46c9068c4f4bfb63_variant_a::grounded_direct_v1
 * sample_id: codenet_46c9068c4f4bfb63_variant_a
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
int first_prefix_reach(const int *arr, int n, int stride, long long threshold)
{
    if (arr == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = (stride < n) ? stride : n;
    long long prefix_before = 0;
    long long prefix = 0;

    while (left < n) {
        int p = left;
        while (p < right) {
            prefix += arr[p];
            ++p;
        }

        if (prefix >= threshold) {
            break;
        }

        prefix_before = prefix;
        left = right;
        if (left >= n) {
            return -1;
        }

        if (arr[left - 1] < 0 && stride > 1) {
            stride -= 1;
        } else if (arr[left - 1] > 0 && stride < n - left) {
            stride += 1;
        }

        right += stride;
        if (right > n) {
            right = n;
        }
    }

    int idx = left;
    long long running = prefix_before;
    while (idx < right) {
        running += arr[idx];
        if (running >= threshold) {
            return idx;
        }
        ++idx;
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int first_prefix_reach(const int *arr, int n, int stride, long long threshold)
{
    if (arr == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = (stride < n) ? stride : n;
    long long prefix_before = 0;
    long long prefix = 0;

    while (left < n) {
        long long block_sum = 0;
        int p = left;
        int len = right - left;

        if (len > 0) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)len);
            int vec_end = right;
            if ((int)vl > 0) {
                vec_end = right - (len % (int)vl);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                while (p < vec_end) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + p), vl);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                    p += (int)vl;
                }

                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
                block_sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);
            }
        }

        while (p < right) {
            block_sum += (long long)arr[p];
            ++p;
        }
        prefix += block_sum;

        if (prefix >= threshold) {
            break;
        }

        prefix_before = prefix;
        left = right;
        if (left >= n) {
            return -1;
        }

        if (arr[left - 1] < 0 && stride > 1) {
            stride -= 1;
        } else if (arr[left - 1] > 0 && stride < n - left) {
            stride += 1;
        }

        right += stride;
        if (right > n) {
            right = n;
        }
    }

    int idx = left;
    long long running = prefix_before;
    while (idx < right) {
        running += arr[idx];
        if (running >= threshold) {
            return idx;
        }
        ++idx;
    }

    return -1;
}
