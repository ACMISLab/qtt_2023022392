/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2045
 * Dataset record id: teacher::codenet_49a49df6cebdca71_variant_a::grounded_direct_v1
 * sample_id: codenet_49a49df6cebdca71_variant_a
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
int decode_binary_stride_reduce(const unsigned long long *codes, int n, int stride, int threshold, int *decoded_out)
{
    int i = 0;
    int total = 0;

    if (codes == 0 || decoded_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        const unsigned long long *p = codes + (long long)i * stride;
        unsigned long long number = *p;
        int value = 0;
        int weight = 1;

        while (number > 0ULL) {
            int digit = (int)(number % 10ULL);
            if (digit == 1) {
                value += weight;
            } else if (digit != 0) {
                value -= weight;
            }

            number /= 10ULL;
            if (weight <= 1073741823) {
                weight <<= 1;
            }
        }

        decoded_out[i] = value;
        if (value >= threshold) {
            total += value;
        } else {
            total -= (threshold - value);
        }

        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_binary_stride_reduce(const unsigned long long *codes, int n, int stride, int threshold, int *decoded_out)
{
    int i = 0;
    int total_tail = 0;

    if (codes == 0 || decoded_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const uint64_t *codes_u64 = (const uint64_t *)codes;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned long long);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        size_t vl = vlmax;
        const uint64_t *base = codes_u64 + (long long)i * (long long)stride;
        vuint64m2_t vnum = __riscv_vlse64_v_u64m2(base, byte_stride, vl);

        vint32m1_t vvalue = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vweight = __riscv_vmv_v_x_i32m1(1, vl);

        while (1) {
            vbool32_t m_active = __riscv_vmsne_vx_u64m2_b32(vnum, 0ULL, vl);
            if (__riscv_vcpop_m_b32(m_active, vl) == 0) {
                break;
            }

            vuint64m2_t vdigit = __riscv_vremu_vx_u64m2(vnum, 10ULL, vl);
            vnum = __riscv_vdivu_vx_u64m2(vnum, 10ULL, vl);

            vbool32_t m_dig1 = __riscv_vmseq_vx_u64m2_b32(vdigit, 1ULL, vl);
            vbool32_t m_dig0 = __riscv_vmseq_vx_u64m2_b32(vdigit, 0ULL, vl);

            vbool32_t m_add = __riscv_vmand_mm_b32(m_active, m_dig1, vl);
            vbool32_t m_nonzero = __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_dig0, vl), vl);
            vbool32_t m_sub = __riscv_vmand_mm_b32(m_nonzero, __riscv_vmnot_m_b32(m_dig1, vl), vl);

            vvalue = __riscv_vadd_vv_i32m1_m(m_add, vvalue, vweight, vl);
            vvalue = __riscv_vsub_vv_i32m1_m(m_sub, vvalue, vweight, vl);
            vweight = __riscv_vsll_vx_i32m1(vweight, 1, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(decoded_out + i), vvalue, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vvalue, threshold, vl);
        vint32m1_t vcontrib = __riscv_vsub_vx_i32m1_m(m_lt, vvalue, threshold, vl);
        vtotal = __riscv_vadd_vv_i32m1(vtotal, vcontrib, vl);
    }

    {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vt = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
        total_tail = __riscv_vmv_x_s_i32m1_i32(vt);
    }

    for (; i < n; ++i) {
        const unsigned long long *p = codes + (long long)i * stride;
        unsigned long long number = *p;
        int value = 0;
        int weight = 1;

        while (number > 0ULL) {
            int digit = (int)(number % 10ULL);
            if (digit == 1) {
                value += weight;
            } else if (digit != 0) {
                value -= weight;
            }

            number /= 10ULL;
            if (weight <= 1073741823) {
                weight <<= 1;
            }
        }

        decoded_out[i] = value;
        if (value >= threshold) {
            total_tail += value;
        } else {
            total_tail -= (threshold - value);
        }
    }

    return total_tail;
}
