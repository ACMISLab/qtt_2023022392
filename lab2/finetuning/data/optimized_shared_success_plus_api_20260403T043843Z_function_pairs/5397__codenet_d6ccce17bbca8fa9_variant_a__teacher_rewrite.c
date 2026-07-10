/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5397
 * Dataset record id: teacher::codenet_d6ccce17bbca8fa9_variant_a::grounded_direct_v1
 * sample_id: codenet_d6ccce17bbca8fa9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int reduce_on_cycle_with_stride(const int *next_idx,
                                const int *data,
                                int n,
                                int start,
                                int stride,
                                int threshold,
                                long long *out_sum) {
    int tortoise, hare, guard, guard_limit;
    int entry, idx, cycle_len;
    long long acc;

    if (!next_idx || !data || !out_sum || n <= 0 || start < 0 || start >= n || stride <= 0) {
        return -1;
    }

    tortoise = start;
    hare = start;
    guard = 0;
    guard_limit = n * 2 + 1;

    do {
        if (tortoise < 0 || tortoise >= n || hare < 0 || hare >= n) {
            return -2;
        }

        tortoise = next_idx[tortoise];

        hare = next_idx[hare];
        if (hare < 0 || hare >= n) {
            return -2;
        }
        hare = next_idx[hare];

        guard++;
    } while (tortoise != hare && guard < guard_limit);

    if (tortoise != hare) {
        return 0;
    }

    tortoise = start;
    while (tortoise != hare) {
        if (tortoise < 0 || tortoise >= n || hare < 0 || hare >= n) {
            return -2;
        }
        tortoise = next_idx[tortoise];
        hare = next_idx[hare];
    }

    entry = tortoise;
    idx = entry;
    cycle_len = 0;
    acc = 0;

    do {
        int sample_index;
        int value;

        if (idx < 0 || idx >= n) {
            return -2;
        }

        sample_index = (idx * stride) % n;
        value = *(data + sample_index);

        if ((value & 1) == 0) {
            acc += value;
        } else if (value > threshold) {
            acc += (long long)(value - threshold);
        } else {
            acc -= (long long)(threshold - value);
        }

        idx = next_idx[idx];
        cycle_len++;
    } while (idx != entry && cycle_len <= n);

    if (cycle_len > n) {
        return -3;
    }

    *out_sum = acc;
    return cycle_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_on_cycle_with_stride(const int *next_idx, const int *data, int n, int start, int stride, int threshold, long long *out_sum)
{
    int tortoise, hare, guard, guard_limit;
    int entry, idx, cycle_len;

    if (!next_idx || !data || !out_sum || n <= 0 || start < 0 || start >= n || stride <= 0) {
        return -1;
    }

    tortoise = start;
    hare = start;
    guard = 0;
    guard_limit = n * 2 + 1;

    do {
        if (tortoise < 0 || tortoise >= n || hare < 0 || hare >= n) {
            return -2;
        }

        tortoise = next_idx[tortoise];

        hare = next_idx[hare];
        if (hare < 0 || hare >= n) {
            return -2;
        }
        hare = next_idx[hare];

        guard++;
    } while (tortoise != hare && guard < guard_limit);

    if (tortoise != hare) {
        return 0;
    }

    tortoise = start;
    while (tortoise != hare) {
        if (tortoise < 0 || tortoise >= n || hare < 0 || hare >= n) {
            return -2;
        }
        tortoise = next_idx[tortoise];
        hare = next_idx[hare];
    }

    entry = tortoise;
    idx = entry;
    cycle_len = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vlmax);
    int values_buf[(int)vlmax];
    for (size_t i = 0; i < vlmax; i++) {
        values_buf[i] = 0;
    }

    do {
        int buffered = 0;
        while (buffered < (int)vlmax) {
            if (idx < 0 || idx >= n) {
                return -2;
            }

            int sample_index = (idx * stride) % n;
            values_buf[buffered++] = data[sample_index];

            idx = next_idx[idx];
            cycle_len++;

            if (idx == entry || cycle_len > n) {
                break;
            }
        }

        vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
        vbool8_t mactive = __riscv_vmsltu_vx_u32m4_b8(vid, (unsigned)buffered, vlmax);

        vint32m4_t vvals = __riscv_vle32_v_i32m4(values_buf, vlmax);
        vint32m4_t vlsb = __riscv_vand_vx_i32m4(vvals, 1, vlmax);
        vbool8_t meven = __riscv_vmseq_vx_i32m4_b8(vlsb, 0, vlmax);

        vint32m4_t vdiff = __riscv_vsub_vx_i32m4(vvals, threshold, vlmax);
        vint32m4_t vcontrib = __riscv_vmerge_vvm_i32m4(vdiff, vvals, meven, vlmax);
        vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m4(vzero32, vcontrib, mactive, vlmax);

        vint64m8_t vcontrib64 = __riscv_vsext_vf2_i64m8(vcontrib, vlmax);
        vacc = __riscv_vadd_vv_i64m8(vacc, vcontrib64, vlmax);

    } while (idx != entry && cycle_len <= n);

    if (cycle_len > n) {
        return -3;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m8_i64m1(vacc, vzero64, vlmax);
    int64_t acc64 = 0;
    __riscv_vse64_v_i64m1(&acc64, vsum, 1);
    long long acc = (long long)acc64;

    *out_sum = acc;
    return cycle_len;
}
