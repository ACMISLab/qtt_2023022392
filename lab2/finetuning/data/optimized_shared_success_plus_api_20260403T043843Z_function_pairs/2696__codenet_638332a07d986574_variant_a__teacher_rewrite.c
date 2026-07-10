/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2696
 * Dataset record id: teacher::codenet_638332a07d986574_variant_a::grounded_direct_v1
 * sample_id: codenet_638332a07d986574_variant_a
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
int strided_threshold_balance(const int *arr, int n, int stride, int target, int limit)
{
    if (arr == 0 || n <= 0 || limit <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int logical_len = (n + stride - 1) / stride;
    int lo = 0;
    int hi = logical_len;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        int v = arr[mid * stride];
        if (v < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    int l = lo - 1;
    int r = lo;
    int used = 0;
    int score = 0;

    while (used < limit && (l >= 0 || r < logical_len)) {
        int take_left = 0;
        if (r >= logical_len) {
            take_left = 1;
        } else if (l >= 0) {
            int dl = arr[l * stride] - target;
            int dr = arr[r * stride] - target;
            if (dl < 0) dl = -dl;
            if (dr < 0) dr = -dr;
            if (dl <= dr) {
                take_left = 1;
            }
        }

        if (take_left) {
            int v = arr[l * stride];
            if (v <= target) {
                score += target - v;
            } else {
                score -= v - target;
            }
            l--;
        } else {
            int v = arr[r * stride];
            if (v >= target) {
                score += v - target;
            } else {
                score -= target - v;
            }
            r++;
        }

        if ((used & 1) == 0) {
            score += used;
        } else {
            score -= used / 2;
        }
        used++;
    }

    return score + lo;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_threshold_balance(const int *arr, int n, int stride, int target, int limit)
{
    if (arr == 0 || n <= 0 || limit <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int logical_len = (n + stride - 1) / stride;
    if (logical_len <= 0) {
        return 0;
    }

    int gathered[logical_len];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < logical_len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(logical_len - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        __riscv_vse32_v_i32m1((int32_t *)(gathered + i), vs, vl);
        i += (int)vl;
    }

    int lo = 0;
    int hi = logical_len;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        int v = gathered[mid];
        if (v < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    int l = lo - 1;
    int r = lo;
    int used = 0;
    int score = 0;

    while (used < limit && (l >= 0 || r < logical_len)) {
        int take_left = 0;
        if (r >= logical_len) {
            take_left = 1;
        } else if (l >= 0) {
            int32_t vals[2];
            vals[0] = gathered[l];
            vals[1] = gathered[r];
            size_t vl2 = __riscv_vsetvl_e32m1(2);
            vint32m1_t vvals = __riscv_vle32_v_i32m1(vals, vl2);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vvals, target, vl2);

            vbool32_t negmask = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl2);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl2);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, negmask, vl2);

            int32_t diffs[2];
            __riscv_vse32_v_i32m1(diffs, vabs, vl2);

            int dl = diffs[0];
            int dr = diffs[1];
            if (dl <= dr) {
                take_left = 1;
            }
        }

        if (take_left) {
            int v = gathered[l];
            if (v <= target) {
                score += target - v;
            } else {
                score -= v - target;
            }
            l--;
        } else {
            int v = gathered[r];
            if (v >= target) {
                score += v - target;
            } else {
                score -= target - v;
            }
            r++;
        }

        if ((used & 1) == 0) {
            score += used;
        } else {
            score -= used / 2;
        }
        used++;
    }

    return score + lo;
}
