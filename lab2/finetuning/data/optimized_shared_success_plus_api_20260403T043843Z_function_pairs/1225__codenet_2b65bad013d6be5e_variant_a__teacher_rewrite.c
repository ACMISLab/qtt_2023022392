/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1225
 * Dataset record id: teacher::codenet_2b65bad013d6be5e_variant_a::grounded_direct_v1
 * sample_id: codenet_2b65bad013d6be5e_variant_a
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
int propagate_stride_activity(const int *input, int n, int stride, int threshold, int cap, int *activity)
{
    if (!input || !activity || n <= 0 || stride <= 0 || cap < 0) {
        return 0;
    }

    int total = 0;

    for (int i = 0; i < n; ++i) {
        activity[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int old = activity[i];
        int v = input[i];

        if (v > threshold) {
            activity[i] = v - threshold;
        } else if (i >= stride && activity[i - stride] > 1) {
            activity[i] = activity[i - stride] - 1;
        }

        if (activity[i] > cap) {
            activity[i] = cap;
        }

        total += activity[i] - old;
    }

    int last = ((n - 1) / stride) * stride;
    for (int i = last - stride; i >= 0; i -= stride) {
        int old = activity[i];

        if (activity[i] == 0 && activity[i + stride] > 1) {
            activity[i] = activity[i + stride] - 1;
        }

        if (activity[i] > cap) {
            activity[i] = cap;
        }

        total += activity[i] - old;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_stride_activity(const int *input, int n, int stride, int threshold, int cap, int *activity)
{
    if (!input || !activity || n <= 0 || stride <= 0 || cap < 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(activity + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; i += stride) {
        int v = input[i];
        int cur;

        if (v > threshold) {
            cur = v - threshold;
        } else if (i >= stride && activity[i - stride] > 1) {
            cur = activity[i - stride] - 1;
        } else {
            cur = 0;
        }

        if (cur > cap) {
            cur = cap;
        }
        activity[i] = cur;
    }

    int last = ((n - 1) / stride) * stride;
    for (int i = last - stride; i >= 0; i -= stride) {
        if (activity[i] == 0 && activity[i + stride] > 1) {
            int cur = activity[i + stride] - 1;
            if (cur > cap) {
                cur = cap;
            }
            activity[i] = cur;
        } else if (activity[i] > cap) {
            activity[i] = cap;
        }
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; k += (int)vlmax) {
        int remaining = count - k;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)remaining, vlmax);
        const int *base = activity + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);
        v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    vint32m1_t vsum1 = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum1);
}
