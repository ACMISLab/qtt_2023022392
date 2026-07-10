/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4086
 * Dataset record id: teacher::codenet_9d3aea1202717565_variant_a::grounded_direct_v1
 * sample_id: codenet_9d3aea1202717565_variant_a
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
int reduce_strided_complements(const int *input, int length, int target, int stride) {
    int freq[64] = {0};
    int i;
    int total = 0;

    if (input == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < length; i += stride) {
        int v = *(input + i);
        if (v >= 0 && v < 64) {
            freq[v] += 1;
        }
    }

    for (i = 0; i < 64; ++i) {
        int b = target - i;
        if (b < i) {
            break;
        }
        if (b >= 0 && b < 64) {
            if (i == b) {
                int c = freq[i];
                total += (c * (c - 1)) / 2;
            } else if (freq[i] > 0 && freq[b] > 0) {
                int matched = freq[i] < freq[b] ? freq[i] : freq[b];
                total += matched * (i + b + 1);
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_complements(const int *input, int length, int target, int stride)
{
    int freq[64] = {0};
    int total = 0;

    if (input == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int32_t *base = (const int32_t *)(input + (ptrdiff_t)k * (ptrdiff_t)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_lt64 = __riscv_vmslt_vx_i32m1_b32(vs, 64, vl);
        vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lt64, vl);

        for (int val = 0; val < 64; ++val) {
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, val, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_valid, m_eq, vl);
            freq[val] += (int)__riscv_vcpop_m_b32(m, vl);
        }

        k += (int)vl;
    }

    for (int i = 0; i < 64; ++i) {
        int b = target - i;
        if (b < i) {
            break;
        }
        if (b >= 0 && b < 64) {
            if (i == b) {
                int c = freq[i];
                total += (c * (c - 1)) / 2;
            } else if (freq[i] > 0 && freq[b] > 0) {
                int matched = freq[i] < freq[b] ? freq[i] : freq[b];
                total += matched * (i + b + 1);
            }
        }
    }

    return total;
}
