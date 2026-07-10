/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4378
 * Dataset record id: teacher::codenet_a902acae51e284b8_variant_a::grounded_direct_v1
 * sample_id: codenet_a902acae51e284b8_variant_a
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
int sieve_stride_conditional_reduce(int limit, int stride, const int *data, int data_len, unsigned char *active, int *accum, int accum_len)
{
    if (limit < 2 || data == 0 || active == 0 || accum == 0 || data_len <= 0 || accum_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < accum_len; ++i) {
        accum[i] = 0;
    }

    for (int i = 0; i <= limit; ++i) {
        active[i] = 1u;
    }
    active[0] = 0u;
    active[1] = 0u;

    for (int p = 2; p * p <= limit; ++p) {
        if (active[p]) {
            for (int m = p * p; m <= limit; m += p) {
                active[m] = 0u;
            }
        }
    }

    int total = 0;
    int prev = 2;
    for (int i = 2; i <= limit; i += stride) {
        if (i >= data_len) {
            break;
        }

        int bucket = (i / stride) % accum_len;
        int value = data[i];

        if (active[i]) {
            int gap = i - prev;
            accum[bucket] += value - gap;
            total += value;
            prev = i;
        } else if ((value & 1) == 0) {
            accum[bucket] -= value / 2;
            total -= value / 2;
        } else {
            accum[bucket] += 1;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_conditional_reduce(int limit, int stride, const int *data, int data_len, unsigned char *active, int *accum, int accum_len)
{
    if (limit < 2 || data == 0 || active == 0 || accum == 0 || data_len <= 0 || accum_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < accum_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(accum_len - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(accum + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i <= limit; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)((limit + 1) - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(active + i), vone, vl);
        i += (int)vl;
    }
    active[0] = 0u;
    active[1] = 0u;

    for (int p = 2; p * p <= limit; ++p) {
        if (active[p]) {
            for (int m = p * p; m <= limit; m += p) {
                active[m] = 0u;
            }
        }
    }

    int total = 0;
    int prev = 2;

    int end = limit;
    if (end >= data_len) {
        end = data_len - 1;
    }

    if (end >= 2) {
        int bucket = (2 / stride) % accum_len;
        for (int i = 2; i <= end; i += stride) {
            int value = data[i];
            int *accp = accum + bucket;

            if (active[i]) {
                int gap = i - prev;
                *accp += value - gap;
                total += value;
                prev = i;
            } else if ((value & 1) == 0) {
                int half = value / 2;
                *accp -= half;
                total -= half;
            } else {
                *accp += 1;
            }

            ++bucket;
            if (bucket == accum_len) {
                bucket = 0;
            }
        }
    }

    return total;
}
