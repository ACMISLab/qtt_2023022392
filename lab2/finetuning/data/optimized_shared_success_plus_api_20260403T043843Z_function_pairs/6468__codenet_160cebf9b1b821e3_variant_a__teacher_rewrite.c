/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6468
 * Dataset record id: teacher::codenet_160cebf9b1b821e3_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_160cebf9b1b821e3_variant_a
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
long long compact_tail_strided(int *data, int length, int sentry, int stride, int threshold) {
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (sentry < -1) {
        sentry = -1;
    } else if (sentry >= length) {
        sentry = length - 1;
    }

    int read = length - 1;
    int write = length - 1;
    long long sum = 0;

    while (read > sentry) {
        int v = data[read];
        if (((read - sentry - 1) % stride) == 0) {
            if (v >= threshold) {
                int kept = v - threshold;
                data[write] = kept;
                sum += kept;
                write--;
            } else {
                sum -= v;
            }
        }
        read--;
    }

    while (write > sentry) {
        data[write] = 0;
        write--;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compact_tail_strided(int *data, int length, int sentry, int stride, int threshold)
{
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (sentry < -1) {
        sentry = -1;
    } else if (sentry >= length) {
        sentry = length - 1;
    }

    int write = length - 1;
    long long sum = 0;

    int first = sentry + 1;
    int last = length - 1;
    if (last >= first) {
        int dist = last - first;
        int offset = dist % stride;
        int read = last - offset;

        int total_elems = dist / stride + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)total_elems);

        ptrdiff_t in_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        ptrdiff_t in_stride_neg = -in_stride;
        ptrdiff_t out_stride = -(ptrdiff_t)sizeof(int);

        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (read > sentry) {
            int remaining = read - sentry;
            int lanes_left = (remaining - 1) / stride + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)lanes_left);

            vint32m1_t v = __riscv_vlse32_v_i32m1(data + read, in_stride_neg, vl);
            vbool32_t mkeep = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);

            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vint64m2_t neg64 = __riscv_vsub_vv_i64m2(vzero64, v64, vl);
            vint64m2_t kept64 = __riscv_vwsub_vx_i64m2(v, threshold, vl);
            vint64m2_t contrib = __riscv_vmerge_vvm_i64m2(neg64, kept64, mkeep, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, contrib, vl);

            size_t kept_n = __riscv_vcpop_m_b32(mkeep, vl);
            if (kept_n != 0) {
                vint32m1_t kept32 = __riscv_vsub_vx_i32m1(v, threshold, vl);
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(kept32, mkeep, vl);
                __riscv_vsse32_v_i32m1(data + write, out_stride, packed, kept_n);
                write -= (int)kept_n;
            }

            read -= (int)vl * stride;
        }

        vint64m1_t init = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, init, vlmax);
        int64_t sum64 = 0;
        __riscv_vse64_v_i64m1(&sum64, red, 1);
        sum = (long long)sum64;
    }

    ptrdiff_t out_stride = -(ptrdiff_t)sizeof(int);
    while (write > sentry) {
        int remaining = write - sentry;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(data + write, out_stride, vzero, vl);
        write -= (int)vl;
    }

    return sum;
}
