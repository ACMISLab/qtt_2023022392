/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4251
 * Dataset record id: teacher::codenet_a351f69cb42697a0_variant_a::grounded_direct_v1
 * sample_id: codenet_a351f69cb42697a0_variant_a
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
int longest_smooth_window(const int *arr, int n, int stride, int max_jump, int k) {
    if (arr == 0 || n <= 0 || stride <= 0 || k < 0) {
        return 0;
    }

    int left = 0;
    int bad_jumps = 0;
    int best_len = 1;
    long curr_sum = arr[0];
    long best_sum = arr[0];

    for (int right = 1; right < n; ++right) {
        int curr = arr[right * stride];
        int prev = arr[(right - 1) * stride];
        curr_sum += curr;

        int diff = curr - prev;
        if (diff > max_jump || diff < -max_jump) {
            bad_jumps++;
        }

        while (left < right && bad_jumps > k) {
            int a = arr[left * stride];
            int b = arr[(left + 1) * stride];
            int d = b - a;
            if (d > max_jump || d < -max_jump) {
                bad_jumps--;
            }
            curr_sum -= a;
            left++;
        }

        int len = right - left + 1;
        if (len > best_len || (len == best_len && curr_sum > best_sum)) {
            best_len = len;
            best_sum = curr_sum;
        }
    }

    return best_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdlib.h>

int longest_smooth_window(const int *arr, int n, int stride, int max_jump, int k)
{
    if (arr == 0 || n <= 0 || stride <= 0 || k < 0) {
        return 0;
    }

    int *values = (int *)malloc((size_t)n * sizeof(int));
    int *bad = (int *)malloc((size_t)n * sizeof(int));
    if (!values || !bad) {
        free(values);
        free(bad);

        int left = 0;
        int bad_jumps = 0;
        int best_len = 1;
        long curr_sum = arr[0];
        long best_sum = arr[0];

        for (int right = 1; right < n; ++right) {
            int curr = arr[(ptrdiff_t)right * (ptrdiff_t)stride];
            int prev = arr[(ptrdiff_t)(right - 1) * (ptrdiff_t)stride];
            curr_sum += curr;

            int diff = curr - prev;
            if (diff > max_jump || diff < -max_jump) {
                bad_jumps++;
            }

            while (left < right && bad_jumps > k) {
                int a = arr[(ptrdiff_t)left * (ptrdiff_t)stride];
                int b = arr[(ptrdiff_t)(left + 1) * (ptrdiff_t)stride];
                int d = b - a;
                if (d > max_jump || d < -max_jump) {
                    bad_jumps--;
                }
                curr_sum -= a;
                left++;
            }

            int len = right - left + 1;
            if (len > best_len || (len == best_len && curr_sum > best_sum)) {
                best_len = len;
                best_sum = curr_sum;
            }
        }

        return best_len;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    values[0] = arr[0];
    bad[0] = 0;

    int prev = values[0];
    for (int i = 1; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vcur =
            __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(values + i, vcur, vl);

        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vdiff, max_jump, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vdiff, -max_jump, vl);
        vbool32_t m_bad = __riscv_vmor_mm_b32(m_hi, m_lo, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vbad = __riscv_vmerge_vxm_i32m1(vzero, 1, m_bad, vl);
        __riscv_vse32_v_i32m1(bad + i, vbad, vl);

        prev = values[i + (int)vl - 1];
        i += (int)vl;
    }

    int left = 0;
    int bad_jumps = 0;
    int best_len = 1;
    long curr_sum = values[0];
    long best_sum = values[0];

    for (int right = 1; right < n; ++right) {
        curr_sum += values[right];
        bad_jumps += bad[right];

        while (left < right && bad_jumps > k) {
            bad_jumps -= bad[left + 1];
            curr_sum -= values[left];
            left++;
        }

        int len = right - left + 1;
        if (len > best_len || (len == best_len && curr_sum > best_sum)) {
            best_len = len;
            best_sum = curr_sum;
        }
    }

    free(bad);
    free(values);
    return best_len;
}
