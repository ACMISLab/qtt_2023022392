/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6558
 * Dataset record id: teacher::codenet_20c8e15d593161dd_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_20c8e15d593161dd_variant_a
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
void stride_bucket_profile(const int *src, int n, int stride, int pivot, int *bucket_max, int *bucket_hits, long long *bucket_score) {
    if (stride <= 0) {
        return;
    }

    for (int b = 0; b < stride; ++b) {
        bucket_max[b] = 0;
        bucket_hits[b] = 0;
        bucket_score[b] = 0;
    }

    if (n <= 0) {
        return;
    }

    for (int b = 0; b < stride; ++b) {
        const int *p = src + b;
        int seen = 0;

        for (int idx = b; idx < n; idx += stride, p += stride) {
            int v = *p;

            if (!seen || v > bucket_max[b]) {
                bucket_max[b] = v;
                seen = 1;
            }

            if (v >= pivot) {
                bucket_hits[b] += 1;
                bucket_score[b] += (long long)(v - pivot);
            } else {
                bucket_score[b] -= (long long)(pivot - v);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void stride_bucket_profile(const int *src, int n, int stride, int pivot, int *bucket_max, int *bucket_hits, long long *bucket_score)
{
    if (stride <= 0) {
        return;
    }

    for (int b = 0; b < stride; ++b) {
        bucket_max[b] = 0;
        bucket_hits[b] = 0;
        bucket_score[b] = 0;
    }

    if (n <= 0) {
        return;
    }

    for (int b = 0; b < stride; ++b) {
        int idx = b;
        int elements = (idx < n) ? ((n - 1 - idx) / stride + 1) : 0;
        if (elements <= 0) {
            continue;
        }

        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)elements);

        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint32m1_t vmax_acc = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);
        vint32m1_t vhit_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int remaining = elements;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const vint32m1_t v =
                __riscv_vlse32_v_i32m1((const int32_t *)(src + idx), byte_stride, vl);
            vmax_acc = __riscv_vmax_vv_i32m1(vmax_acc, v, vl);

            const vint32m1_t vdelta = __riscv_vsub_vx_i32m1(v, pivot, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vdelta, 0, vl), vl);

            const vbool32_t hit = __riscv_vmsge_vx_i32m1_b32(v, pivot, vl);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, hit, vl);
            vhit_acc = __riscv_vadd_vv_i32m1(vhit_acc, vone, vl);

            idx += (int)vl * stride;
            remaining -= (int)vl;
        }

        const vint32m1_t vred_init = __riscv_vmv_v_x_i32m1((-2147483647 - 1), 1);
        const vint32m1_t vred_max = __riscv_vredmax_vs_i32m1_i32m1(vmax_acc, vred_init, vlmax);
        bucket_max[b] = __riscv_vmv_x_s_i32m1_i32(vred_max);

        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, 1);
        const vint32m1_t vred_hits = __riscv_vredsum_vs_i32m1_i32m1(vhit_acc, vzero32, vlmax);
        bucket_hits[b] = __riscv_vmv_x_s_i32m1_i32(vred_hits);

        __riscv_vsetvl_e64m2(vlmax);
        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        bucket_score[b] =
            __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));
    }
}
