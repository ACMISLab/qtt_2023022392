/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1814
 * Dataset record id: teacher::codenet_413e109e86bd8061_variant_a::grounded_direct_v1
 * sample_id: codenet_413e109e86bd8061_variant_a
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
int merge_stride_reduce(const int *src, int left, int mid, int right, int stride, int *dst, int threshold, long long *reduction)
{
    int i = left;
    int j = mid;
    int k = left;
    long long acc = 0;

    if (stride <= 0 || left < 0 || mid < left || right < mid) {
        if (reduction) {
            *reduction = 0;
        }
        return -1;
    }

    while (i < mid && j < right) {
        int lv = *(src + i * stride);
        int rv = *(src + j * stride);
        int chosen;

        if (lv <= rv) {
            chosen = lv;
            i++;
        } else {
            chosen = rv;
            j++;
        }

        *(dst + k * stride) = chosen;
        if (chosen > threshold || (((k - left) % 3) == 0 && chosen == threshold)) {
            acc += chosen;
        }
        k++;
    }

    if (j == right) {
        while (i < mid) {
            int v = *(src + i * stride);
            *(dst + k * stride) = v;
            if (v > threshold) {
                acc += v;
            }
            i++;
            k++;
        }
    } else {
        while (j < right) {
            int v = *(src + j * stride);
            *(dst + k * stride) = v;
            if (v > threshold) {
                acc += v;
            }
            j++;
            k++;
        }
    }

    if (reduction) {
        *reduction = acc;
    }
    return k - left;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_stride_reduce(const int *src, int left, int mid, int right, int stride, int *dst, int threshold, long long *reduction)
{
    int i = left;
    int j = mid;
    int k = left;
    long long acc = 0;

    if (stride <= 0 || left < 0 || mid < left || right < mid) {
        if (reduction) {
            *reduction = 0;
        }
        return -1;
    }

    while (i < mid && j < right) {
        int lv = *(src + i * stride);
        int rv = *(src + j * stride);
        int chosen;

        if (lv <= rv) {
            chosen = lv;
            i++;
        } else {
            chosen = rv;
            j++;
        }

        *(dst + k * stride) = chosen;
        if (chosen > threshold || (((k - left) % 3) == 0 && chosen == threshold)) {
            acc += chosen;
        }
        k++;
    }

    {
        long byte_stride = (long)stride * (long)sizeof(int);

        int idx = (j == right) ? i : j;
        int end_idx = (j == right) ? mid : right;
        int remaining = end_idx - idx;

        const int *sbase = src + idx * stride;
        int *dbase = dst + k * stride;

        __SIZE_TYPE__ vlmax = __riscv_vsetvl_e32m1((__SIZE_TYPE__)-1);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint64m2_t vacc = __riscv_vwadd_vx_i64m2(vzero32, 0, vlmax);

        while (remaining > 0) {
            __SIZE_TYPE__ vl = __riscv_vsetvl_e32m1((__SIZE_TYPE__)remaining);
            vint32m1_t vv = __riscv_vlse32_v_i32m1(sbase, byte_stride, vl);
            __riscv_vsse32_v_i32m1(dbase, byte_stride, vv, vl);

            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, vv, m, vl);
            vint64m2_t vw = __riscv_vwadd_vx_i64m2(vsel, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vw, vl);

            sbase += (int)vl * stride;
            dbase += (int)vl * stride;
            k += (int)vl;
            remaining -= (int)vl;
        }

        __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
        acc += (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    if (reduction) {
        *reduction = acc;
    }
    return k - left;
}
