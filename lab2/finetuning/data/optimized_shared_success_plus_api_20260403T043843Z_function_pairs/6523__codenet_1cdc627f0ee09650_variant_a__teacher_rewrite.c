/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6523
 * Dataset record id: teacher::codenet_1cdc627f0ee09650_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1cdc627f0ee09650_variant_a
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
int summarize_strided_signal(const int *signal,
                             int length,
                             int stride,
                             int skip_value,
                             int *bucket_first_pos,
                             int *bucket_count,
                             int bucket_size,
                             int *running_sum_out) {
    if (signal == 0 || bucket_first_pos == 0 || bucket_count == 0 || running_sum_out == 0) {
        return -1;
    }
    if (length <= 0 || stride <= 0 || bucket_size <= 0) {
        return -1;
    }

    for (int b = 0; b < bucket_size; ++b) {
        bucket_first_pos[b] = -1;
        bucket_count[b] = 0;
    }

    int running = 0;
    int out_idx = 0;

    for (int i = 0; i < length; i += stride) {
        int v = signal[i];
        if (v == skip_value) {
            running_sum_out[out_idx++] = running;
            continue;
        }

        int bucket = v % bucket_size;
        if (bucket < 0) {
            bucket += bucket_size;
        }

        if (bucket_first_pos[bucket] < 0) {
            bucket_first_pos[bucket] = i;
            running += v;
        } else {
            int distance = i - bucket_first_pos[bucket];
            if (distance > stride) {
                running += v / 2;
            } else {
                running -= v;
            }
        }

        bucket_count[bucket] += 1;
        if (bucket_count[bucket] > 1 && (bucket_count[bucket] & 1) == 0) {
            running -= bucket;
        } else if ((v & 1) != 0) {
            running += bucket;
        }

        running_sum_out[out_idx++] = running;
    }

    int repeat_penalty = 0;
    for (int b = 0; b < bucket_size; ++b) {
        if (bucket_count[b] > 1) {
            repeat_penalty += bucket_count[b] - 1;
        }
    }

    return running - repeat_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_signal(const int *signal, int length, int stride, int skip_value, int *bucket_first_pos, int *bucket_count, int bucket_size, int *running_sum_out)
{
    if (signal == 0 || bucket_first_pos == 0 || bucket_count == 0 || running_sum_out == 0) {
        return -1;
    }
    if (length <= 0 || stride <= 0 || bucket_size <= 0) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)bucket_size);
    vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int b = 0; b < bucket_size;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_size - b));
        __riscv_vse32_v_i32m1((int32_t *)(bucket_first_pos + b), vminus1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bucket_count + b), vzero, vl);
        b += (int)vl;
    }

    int running = 0;
    int out_idx = 0;
    for (int i = 0; i < length; i += stride) {
        int v = signal[i];
        if (v == skip_value) {
            running_sum_out[out_idx++] = running;
            continue;
        }

        int bucket = v % bucket_size;
        if (bucket < 0) {
            bucket += bucket_size;
        }

        if (bucket_first_pos[bucket] < 0) {
            bucket_first_pos[bucket] = i;
            running += v;
        } else {
            int distance = i - bucket_first_pos[bucket];
            if (distance > stride) {
                running += v / 2;
            } else {
                running -= v;
            }
        }

        bucket_count[bucket] += 1;
        if (bucket_count[bucket] > 1 && (bucket_count[bucket] & 1) == 0) {
            running -= bucket;
        } else if ((v & 1) != 0) {
            running += bucket;
        }

        running_sum_out[out_idx++] = running;
    }

    vint32m1_t vpen = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int b = 0; b < bucket_size;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_size - b));
        vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(bucket_count + b), vl);
        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vcnt, 1, vl);
        vint32m1_t vsub1 = __riscv_vsub_vx_i32m1(vcnt, 1, vl);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vsub1, m_gt1, vl);
        vpen = __riscv_vadd_vv_i32m1(vpen, vadd, vl);
        b += (int)vl;
    }
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vpen, vzero, vlmax);
    int repeat_penalty = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    return running - repeat_penalty;
}
