/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2353
 * Dataset record id: teacher::codenet_55853c422c3ae9a4_variant_a::grounded_direct_v1
 * sample_id: codenet_55853c422c3ae9a4_variant_a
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
int locate_stride_bucket_and_reduce(const int *arr, int n, int x, int stride, long long *score_out)
{
    if (!arr || !score_out || n <= 0 || stride <= 0) {
        return -1;
    }

    int l = 0;
    int r = (n - 1) / stride;
    int found = -1;

    while (l <= r) {
        int mid = l + (r - l) / 2;
        int idx = mid * stride;
        int v = arr[idx];

        if (v == x) {
            found = idx;
            break;
        }

        if (v < x) {
            l = mid + 1;
        } else {
            r = mid - 1;
        }
    }

    if (found < 0) {
        int max_slot = (n - 1) / stride;
        int left_idx = (r >= 0) ? r * stride : -1;
        int right_idx = (l <= max_slot) ? l * stride : -1;

        if (left_idx < 0) {
            found = right_idx;
        } else if (right_idx < 0) {
            found = left_idx;
        } else {
            int dl = arr[left_idx] - x;
            int dr = arr[right_idx] - x;
            if (dl < 0) dl = -dl;
            if (dr < 0) dr = -dr;
            found = (dl <= dr) ? left_idx : right_idx;
        }
    }

    if (found < 0) {
        return -1;
    }

    long long score = 0;
    int start = found - 3 * stride;
    int end = found + 3 * stride;

    if (start < 0) start = 0;
    if (end >= n) end = n - 1;

    int i = start;
    while (i <= end) {
        int delta = arr[i] - x;
        if (delta >= 0) {
            score += (long long)delta;
        } else {
            score -= (long long)delta;
        }

        if (arr[i] < arr[found]) {
            score += 1;
        } else if (arr[i] > arr[found]) {
            score -= 1;
        }

        i += stride;
    }

    *score_out = score;
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_stride_bucket_and_reduce(const int *arr, int n, int x, int stride, long long *score_out)
{
    if (!arr || !score_out || n <= 0 || stride <= 0) {
        return -1;
    }

    int l = 0;
    int r = (n - 1) / stride;
    int found = -1;

    while (l <= r) {
        int mid = l + (r - l) / 2;
        int idx = mid * stride;
        int v = arr[idx];

        if (v == x) {
            found = idx;
            break;
        }

        if (v < x) {
            l = mid + 1;
        } else {
            r = mid - 1;
        }
    }

    if (found < 0) {
        int max_slot = (n - 1) / stride;
        int left_idx = (r >= 0) ? (r * stride) : -1;
        int right_idx = (l <= max_slot) ? (l * stride) : -1;

        if (left_idx < 0) {
            found = right_idx;
        } else if (right_idx < 0) {
            found = left_idx;
        } else {
            int dl = arr[left_idx] - x;
            int dr = arr[right_idx] - x;
            if (dl < 0) dl = -dl;
            if (dr < 0) dr = -dr;
            found = (dl <= dr) ? left_idx : right_idx;
        }
    }

    if (found < 0) {
        return -1;
    }

    int start = found - 3 * stride;
    int end = found + 3 * stride;
    if (start < 0) start = 0;
    if (end >= n) end = n - 1;

    int found_value = arr[found];
    int slots = (end - start) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)slots);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int processed = 0;
    while (processed < slots) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(slots - processed));
        const int *base = arr + start + processed * stride;

        vint32m1_t vvals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vvals, x, vl);

        vint64m2_t vabs = __riscv_vsext_vf2_i64m2(vdelta, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vabs, 0, vl);
        vabs = __riscv_vneg_v_i64m2_m(mneg, vabs, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vvals, found_value, vl);
        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vvals, found_value, vl);
        vabs = __riscv_vadd_vx_i64m2_m(mlt, vabs, 1, vl);
        vabs = __riscv_vadd_vx_i64m2_m(mgt, vabs, -1, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, vabs, vl);
        processed += (int)vl;
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, (size_t)1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t partial = 0;
    __riscv_vse64_v_i64m1(&partial, vred, (size_t)1);

    long long score = (long long)partial;
    *score_out = score;
    return found;
}
