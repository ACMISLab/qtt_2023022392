/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3694
 * Dataset record id: teacher::codenet_8d7d6fbe9f009b93_variant_a::grounded_direct_v1
 * sample_id: codenet_8d7d6fbe9f009b93_variant_a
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
int bounded_stride_abs_prefix(const int *arr, int n, int stride, long long limit, long long *selected_sum) {
    int start = 0;
    int end = n - 1;
    int ans = -1;
    long long best = 0;

    if (selected_sum) {
        *selected_sum = 0;
    }
    if (arr == 0 || n <= 0 || stride <= 0 || limit < 0) {
        return -1;
    }

    while (start <= end) {
        int mid = start + (end - start) / 2;
        long long val = 0;
        int exceeded = 0;
        int i = 0;

        while (i <= mid) {
            long long x = *(arr + i);
            if (x < 0) {
                x = -x;
            }
            if (val > limit - x) {
                exceeded = 1;
                break;
            }
            val += x;
            i += stride;
        }

        if (!exceeded) {
            ans = mid;
            best = val;
            start = mid + 1;
        } else {
            end = mid - 1;
        }
    }

    if (selected_sum) {
        *selected_sum = best;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bounded_stride_abs_prefix(const int *arr, int n, int stride, long long limit, long long *selected_sum)
{
    int start = 0;
    int end = n - 1;
    int ans = -1;
    long long best = 0;

    if (selected_sum) {
        *selected_sum = 0;
    }
    if (arr == 0 || n <= 0 || stride <= 0 || limit < 0) {
        return -1;
    }

    while (start <= end) {
        int mid = start + (end - start) / 2;
        long long val = 0;
        int exceeded = 0;

        size_t count = (size_t)mid / (size_t)stride + 1u;
        if ((ptrdiff_t)stride <= PTRDIFF_MAX / (ptrdiff_t)sizeof(int)) {
            const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            const size_t vlmax = __riscv_vsetvl_e64m2(count);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            size_t done = 0;
            while (done < count) {
                size_t vl = __riscv_vsetvl_e64m2(count - done);
                const int *base = arr + (ptrdiff_t)done * (ptrdiff_t)stride;
                vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
                vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
                vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(v64, vneg, mneg, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vabs, vl);
                done += vl;
            }

            val = (long long)__riscv_vmv_x_s_i64m1_i64(
                __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
            exceeded = (val > limit);
        } else {
            int i = 0;
            while (i <= mid) {
                long long x = (long long)*(arr + i);
                if (x < 0) {
                    x = -x;
                }
                if (val > limit - x) {
                    exceeded = 1;
                    break;
                }
                val += x;
                i += stride;
            }
        }

        if (!exceeded) {
            ans = mid;
            best = val;
            start = mid + 1;
        } else {
            end = mid - 1;
        }
    }

    if (selected_sum) {
        *selected_sum = best;
    }
    return ans;
}
