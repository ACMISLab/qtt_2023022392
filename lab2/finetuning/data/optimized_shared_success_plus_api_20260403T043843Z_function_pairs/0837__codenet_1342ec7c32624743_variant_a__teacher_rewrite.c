/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0837
 * Dataset record id: teacher::codenet_1342ec7c32624743_variant_a::grounded_direct_v1
 * sample_id: codenet_1342ec7c32624743_variant_a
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
int build_strided_lis_frontier(const int *arr, int n, int stride, int *frontier, int frontier_cap, long long *frontier_sum) {
    if (frontier_sum != 0) {
        *frontier_sum = 0;
    }
    if (arr == 0 || frontier == 0 || frontier_sum == 0 || n <= 0 || stride <= 0 || frontier_cap <= 0) {
        return 0;
    }

    int len = 0;
    for (int i = 0; i < n; ++i) {
        int x = arr[i * stride];

        int lo = 0;
        int hi = len;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (frontier[mid] < x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        if (lo < frontier_cap) {
            if (lo == len) {
                frontier[len] = x;
                ++len;
            } else if (x < frontier[lo]) {
                frontier[lo] = x;
            }
        } else if (x < frontier[frontier_cap - 1]) {
            frontier[frontier_cap - 1] = x;
        }
    }

    long long sum = 0;
    for (int i = 0; i < len; ++i) {
        sum += frontier[i];
    }
    *frontier_sum = sum;
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_lis_frontier(const int *arr, int n, int stride, int *frontier, int frontier_cap, long long *frontier_sum)
{
    if (frontier_sum != 0) {
        *frontier_sum = 0;
    }
    if (arr == 0 || frontier == 0 || frontier_sum == 0 || n <= 0 || stride <= 0 || frontier_cap <= 0) {
        return 0;
    }

    int len = 0;
    const int *arrp = arr;
    for (int i = 0; i < n; ++i) {
        int x = *arrp;
        arrp += stride;

        int lo = 0;
        int hi = len;
        while (lo < hi) {
            int mid = lo + ((hi - lo) >> 1);
            if (frontier[mid] < x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        if (lo < frontier_cap) {
            if (lo == len) {
                frontier[len++] = x;
            } else if (x < frontier[lo]) {
                frontier[lo] = x;
            }
        } else if (x < frontier[frontier_cap - 1]) {
            frontier[frontier_cap - 1] = x;
        }
    }

    long long sum = 0;
    if (len > 0) {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)len);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int j = 0;
        while (j < len) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(len - j));
            vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)(frontier + j), vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
            j += (int)vl;
        }

        size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t out;
        __riscv_vse64_v_i64m1(&out, vsum, vl1);
        sum = (long long)out;
    }

    *frontier_sum = sum;
    return len;
}
