/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3344
 * Dataset record id: teacher::codenet_7f55d5868dfe8963_variant_a::grounded_direct_v1
 * sample_id: codenet_7f55d5868dfe8963_variant_a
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
int gather_unique_stride_reduce(const int *src, int n, int stride, int low, int high, int *dst, int dst_cap, long long *weighted_sum) {
    if (n <= 0 || dst_cap < 0 || src == 0 || dst == 0) {
        if (weighted_sum) {
            *weighted_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int count = 0;
    long long sum = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(src + i);
        if (v < low || v > high) {
            continue;
        }

        int pos = -1;
        for (int j = 0; j < count; ++j) {
            if (dst[j] == v) {
                pos = j;
                break;
            }
        }

        if (pos < 0) {
            if (count < dst_cap) {
                dst[count] = v;
                ++count;
            }
        } else {
            int next = pos + 1;
            if (next < count && dst[next] < v) {
                dst[next] += 1;
            }
        }

        sum += (long long)v * (1 + (i / stride));
    }

    if (weighted_sum) {
        *weighted_sum = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_unique_stride_reduce(const int *src, int n, int stride, int low, int high, int *dst, int dst_cap, long long *weighted_sum)
{
    if (n <= 0 || dst_cap < 0 || src == 0 || dst == 0) {
        if (weighted_sum) {
            *weighted_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int count = 0;
    long long sum = 0;

    int step = 0;
    for (int i = 0; i < n; i += stride, ++step) {
        int v = src[i];
        if (v < low || v > high) {
            continue;
        }

        int pos = -1;
        for (int j = 0; j < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
            vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dst + j), vl);
            vbool32_t mmatch = __riscv_vmseq_vx_i32m1_b32(vdst, v, vl);
            long lane = __riscv_vfirst_m_b32(mmatch, vl);
            if (lane >= 0) {
                pos = j + (int)lane;
                break;
            }
            j += (int)vl;
        }

        if (pos < 0) {
            if (count < dst_cap) {
                dst[count] = v;
                ++count;
            }
        } else {
            int next = pos + 1;
            if (next < count && dst[next] < v) {
                dst[next] += 1;
            }
        }

        sum += (long long)v * (long long)(step + 1);
    }

    if (weighted_sum) {
        *weighted_sum = sum;
    }
    return count;
}
