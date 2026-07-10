/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6789
 * Dataset record id: teacher::codenet_4d819d93970bd740_variant_a::grounded_direct_v1
 * sample_id: codenet_4d819d93970bd740_variant_a
 * split: val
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
int count_strided_segment_matches(const int *data, int n, int start, int stride, int segment_len, int target, int *segment_sums) {
    if (data == 0 || segment_sums == 0 || n <= 0 || stride <= 0 || segment_len <= 0 || start < 0 || start >= n) {
        return 0;
    }

    int matches = 0;
    int out_idx = 0;

    for (int base = start; base + (segment_len - 1) * stride < n; base += stride) {
        const int *base_ptr = data + base;
        int sum = 0;

        for (int k = 0; k < segment_len; ++k) {
            sum += *(base_ptr + k * stride);
        }

        segment_sums[out_idx] = sum;
        if (sum == target) {
            matches++;
        } else if (sum > target) {
            segment_sums[out_idx] = target + (sum - target) / 2;
        }
        out_idx++;
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_segment_matches(const int *data, int n, int start, int stride, int segment_len, int target, int *segment_sums)
{
    if (data == 0 || segment_sums == 0 || n <= 0 || stride <= 0 || segment_len <= 0 || start < 0 || start >= n) {
        return 0;
    }

    int matches = 0;
    int out_idx = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int base = start; base + (segment_len - 1) * stride < n; base += stride) {
        const int *base_ptr = data + base;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)segment_len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int k = 0; k < segment_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(segment_len - k));
            const int32_t *p = (const int32_t *)(base_ptr + (ptrdiff_t)k * (ptrdiff_t)stride);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vs, vl);
            k += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int sum = __riscv_vmv_x_s_i32m1_i32(vred);

        segment_sums[out_idx] = sum;
        if (sum == target) {
            matches++;
        } else if (sum > target) {
            segment_sums[out_idx] = target + (sum - target) / 2;
        }
        out_idx++;
    }

    return matches;
}
