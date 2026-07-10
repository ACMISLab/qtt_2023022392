/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3761
 * Dataset record id: teacher::codenet_909a27e9029326a5_variant_a::grounded_direct_v1
 * sample_id: codenet_909a27e9029326a5_variant_a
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
long long stride_filtered_compact_sum(const int *src, int n, int stride, int cutoff, unsigned char *mark, int *dst) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        mark[i] = 0;
        dst[i] = 0;
    }

    for (int i = 1; i < n; i += 2) {
        mark[i] = 1;
    }

    for (int i = 3; i < n; i += 2) {
        if (mark[i] && src[i] >= cutoff) {
            for (long long j = (long long)i * 2; j < n; j += i) {
                mark[(int)j] = 0;
            }
        }
    }

    long long total = 0;
    int out_pos = 0;
    for (int idx = 0; idx < n; idx += stride) {
        int value = src[idx];
        if (mark[idx]) {
            int adjusted = value - cutoff;
            if (adjusted < 0) {
                adjusted = -adjusted;
            }
            dst[out_pos++] = adjusted;
            total += (long long)adjusted;
        } else if ((idx & 1) == 0 && out_pos > 0) {
            int bit = value & 1;
            dst[out_pos - 1] += bit;
            total -= (long long)bit;
        }
    }

    for (int i = out_pos; i < n; ++i) {
        dst[i] = 0;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_filtered_compact_sum(const int *src, int n, int stride, int cutoff, unsigned char *mark, int *dst)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t z8 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(mark + i, z8, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + i, z32, vl);
        i += (int)vl;
    }

    if (n > 1) {
        int odd_count = n / 2;
        unsigned char *p = mark + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)2;
        while (odd_count > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)odd_count);
            vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vsse8_v_u8m1(p, byte_stride, ones, vl);
            p += (ptrdiff_t)vl * 2;
            odd_count -= (int)vl;
        }
    }

    for (i = 3; i < n; i += 2) {
        if (mark[i] && src[i] >= cutoff) {
            long long start = (long long)i * 2;
            if (start < (long long)n) {
                int remaining = (int)(((long long)(n - 1) - start) / (long long)i) + 1;
                unsigned char *p = mark + (int)start;
                ptrdiff_t byte_stride = (ptrdiff_t)i;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                    vuint8m1_t z8 = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1(p, byte_stride, z8, vl);
                    p += (ptrdiff_t)vl * byte_stride;
                    remaining -= (int)vl;
                }
            }
        }
    }

    long long total = 0;
    int out_pos = 0;
    for (int idx = 0; idx < n; idx += stride) {
        int value = src[idx];
        if (mark[idx]) {
            int adjusted = value - cutoff;
            if (adjusted < 0) {
                adjusted = -adjusted;
            }
            dst[out_pos++] = adjusted;
            total += (long long)adjusted;
        } else if ((idx & 1) == 0 && out_pos > 0) {
            int bit = value & 1;
            dst[out_pos - 1] += bit;
            total -= (long long)bit;
        }
    }

    i = out_pos;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + i, z32, vl);
        i += (int)vl;
    }

    return total;
}
