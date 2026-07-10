/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3783
 * Dataset record id: teacher::codenet_916e959d72e5d9ca_variant_a::grounded_direct_v1
 * sample_id: codenet_916e959d72e5d9ca_variant_a
 * split: train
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
int reduce_digit_weighted_stride(const int *data, int length, int stride, int min_digits, long long *out_sum) {
    int idx = 0;
    int hits = 0;
    long long sum = 0;

    if (data == 0 || out_sum == 0 || length <= 0 || stride <= 0 || min_digits <= 0) {
        return 0;
    }

    while (idx < length) {
        long long value = (long long)data[idx];
        long long x = value;
        int digits = 1;

        if (x < 0) {
            x = -x;
        }

        while (x >= 10) {
            x /= 10;
            digits++;
        }

        if (digits >= min_digits) {
            sum += value;
            hits++;
        }

        idx += stride;
    }

    *out_sum = sum;
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_digit_weighted_stride(const int *data, int length, int stride, int min_digits, long long *out_sum)
{
    if (data == 0 || out_sum == 0 || length <= 0 || stride <= 0 || min_digits <= 0) {
        return 0;
    }

    if (min_digits > 10) {
        *out_sum = 0;
        return 0;
    }

    long long threshold = 0;
    if (min_digits > 1) {
        switch (min_digits) {
        case 2: threshold = 10LL; break;
        case 3: threshold = 100LL; break;
        case 4: threshold = 1000LL; break;
        case 5: threshold = 10000LL; break;
        case 6: threshold = 100000LL; break;
        case 7: threshold = 1000000LL; break;
        case 8: threshold = 10000000LL; break;
        case 9: threshold = 100000000LL; break;
        default: threshold = 1000000000LL; break;
        }
    }

    const long byte_stride = (long)stride * (long)sizeof(int);
    const size_t count = (size_t)((length - 1) / stride + 1);

    size_t vlmax = __riscv_vsetvl_e64m2(count);
    if (vlmax == 0) {
        *out_sum = 0;
        return 0;
    }

    vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vone64 = __riscv_vmv_v_x_i64m2(1, vlmax);

    vint64m2_t sum_acc = vzero64;
    vint64m2_t hits_acc = vzero64;

    size_t i = 0;
    size_t vec_end = (count / vlmax) * vlmax;
    for (; i < vec_end; i += vlmax) {
        const int32_t *base = (const int32_t *)(data + i * (size_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);

        vint64m2_t v64 = __riscv_vwmul_vv_i64m2(v, vone32, vlmax);

        vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vlmax);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vlmax);
        vint64m2_t abs = __riscv_vmerge_vvm_i64m2(v64, vneg, neg, vlmax);

        vbool32_t hit;
        if (min_digits == 1) {
            hit = __riscv_vmsge_vx_i64m2_b32(abs, 0, vlmax);
        } else {
            hit = __riscv_vmsge_vx_i64m2_b32(abs, threshold, vlmax);
        }

        vint64m2_t contrib = __riscv_vmerge_vvm_i64m2(vzero64, v64, hit, vlmax);
        sum_acc = __riscv_vadd_vv_i64m2(sum_acc, contrib, vlmax);

        vint64m2_t add_hits = __riscv_vmerge_vvm_i64m2(vzero64, vone64, hit, vlmax);
        hits_acc = __riscv_vadd_vv_i64m2(hits_acc, add_hits, vlmax);
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red_sum = __riscv_vredsum_vs_i64m2_i64m1(sum_acc, vzero1, vlmax);
    vint64m1_t red_hits = __riscv_vredsum_vs_i64m2_i64m1(hits_acc, vzero1, vlmax);

    int64_t red_tmp[1];
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(red_tmp, red_sum, vl1);
    long long sum = (long long)red_tmp[0];
    __riscv_vse64_v_i64m1(red_tmp, red_hits, vl1);
    int hits = (int)red_tmp[0];

    for (; i < count; ++i) {
        long long value = (long long)data[i * (size_t)stride];
        long long x = value;
        if (x < 0) x = -x;
        if (min_digits == 1 || x >= threshold) {
            sum += value;
            hits += 1;
        }
    }

    *out_sum = sum;
    return hits;
}
