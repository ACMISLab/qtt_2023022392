/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3323
 * Dataset record id: teacher::codenet_7e107a99b934584b_variant_a::grounded_direct_v1
 * sample_id: codenet_7e107a99b934584b_variant_a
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
int stride_fold_adjust(const int *src, int n, int stride, int limit, int *buf)
{
    if (src == 0 || buf == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int w = 0;
    int idx = 0;
    while (idx < n) {
        buf[w++] = src[idx];
        idx += stride;
    }

    int left = 0;
    int right = w - 1;
    int penalty = 0;
    while (left < right) {
        int a = buf[left];
        int b = buf[right];
        int diff = a - b;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff > limit) {
            int mid = (a + b) / 2;
            buf[left] = mid;
            buf[right] = mid;
            penalty += diff - limit;
        } else {
            penalty -= (limit - diff) / 2;
        }

        ++left;
        --right;
    }

    if (left == right) {
        if (buf[left] > limit) {
            penalty += buf[left] - limit;
            buf[left] = limit;
        } else if (buf[left] < -limit) {
            penalty += -limit - buf[left];
            buf[left] = -limit;
        }
    }

    int reduced = 0;
    for (int i = 0; i < w; ++i) {
        if ((i & 1) == 0) {
            reduced += buf[i];
        } else {
            reduced -= buf[i];
        }
    }

    return reduced - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_fold_adjust(const int *src, int n, int stride, int limit, int *buf)
{
    if (src == 0 || buf == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int w = (int)(((int64_t)(n - 1) / (int64_t)stride) + 1);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < w; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(w - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(buf + i, vs, vl);
        i += (int)vl;
    }

    int left = 0;
    int right = w - 1;
    int penalty = 0;
    while (left < right) {
        int a = buf[left];
        int b = buf[right];
        int diff = a - b;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff > limit) {
            int mid = (a + b) / 2;
            buf[left] = mid;
            buf[right] = mid;
            penalty += diff - limit;
        } else {
            penalty -= (limit - diff) / 2;
        }

        ++left;
        --right;
    }

    if (left == right) {
        if (buf[left] > limit) {
            penalty += buf[left] - limit;
            buf[left] = limit;
        } else if (buf[left] < -limit) {
            penalty += -limit - buf[left];
            buf[left] = -limit;
        }
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)w);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    int pairs = w >> 1;
    ptrdiff_t pair_byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
    for (int p = 0; p < pairs; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - p));
        vint32m1_t ve = __riscv_vlse32_v_i32m1((const int32_t *)(buf + 2 * (ptrdiff_t)p), pair_byte_stride, vl);
        vint32m1_t vo = __riscv_vlse32_v_i32m1((const int32_t *)(buf + 2 * (ptrdiff_t)p + 1), pair_byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, ve, vl);
        vacc = __riscv_vsub_vv_i32m1(vacc, vo, vl);
        p += (int)vl;
    }

    if (w & 1) {
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vint32m1_t vlast = __riscv_vle32_v_i32m1((const int32_t *)(buf + (ptrdiff_t)w - 1), vl1);
        vacc = __riscv_vadd_vv_i32m1(vacc, vlast, vl1);
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vl_acc), vl_acc);
    int32_t reduced_tmp = 0;
    __riscv_vse32_v_i32m1(&reduced_tmp, vres, 1);
    int reduced = (int)reduced_tmp;

    return reduced - penalty;
}
