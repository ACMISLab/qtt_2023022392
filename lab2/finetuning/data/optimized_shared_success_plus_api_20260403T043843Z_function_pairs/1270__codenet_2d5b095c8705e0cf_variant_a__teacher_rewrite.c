/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1270
 * Dataset record id: teacher::codenet_2d5b095c8705e0cf_variant_a::grounded_direct_v1
 * sample_id: codenet_2d5b095c8705e0cf_variant_a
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
int strided_prime_delta_sum(const int *values, int n, int stride, int *tags) {
    if (!values || !tags || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ++i) {
        tags[i] = 0;
    }

    int sum = 0;
    int prev_prime = 0;
    int has_prev = 0;

    for (int i = 0; i < n; i += stride) {
        int x = *(values + i);
        int is_prime = 1;

        if (x < 2) {
            is_prime = 0;
        } else if ((x & 1) == 0) {
            is_prime = (x == 2);
        } else {
            for (int d = 3; (long long)d * (long long)d <= (long long)x; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            tags[i] = 1;
            if (has_prev) {
                sum += x - prev_prime;
            } else {
                sum += x;
                has_prev = 1;
            }
            prev_prime = x;
        } else if (x > 0) {
            tags[i] = -1;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_prime_delta_sum(const int *values, int n, int stride, int *tags)
{
    if (!values || !tags || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(tags + i), vzero, vl);
        i += (int)vl;
    }

    const int steps = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int last_prime = 0;
    int have_prime = 0;

    for (int t = 0; t < steps; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - t));
        const int *base_values = values + (ptrdiff_t)t * (ptrdiff_t)stride;
        int *base_tags = tags + (ptrdiff_t)t * (ptrdiff_t)stride;

        const vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)base_values, byte_stride, vl);

        vbool32_t m_prime = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);

        const vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        const vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        const vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        const vbool32_t m_even_gt2 =
            __riscv_vmand_mm_b32(m_even, __riscv_vmnot_m_b32(m_eq2, vl), vl);
        const vbool32_t m_composite = __riscv_vmand_mm_b32(m_prime, m_even_gt2, vl);
        m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_composite, vl), vl);

        for (int d = 3;; d += 2) {
            const int64_t dd64 = (int64_t)d * (int64_t)d;
            if (dd64 > 0x7fffffffLL) {
                break;
            }

            const int32_t dd = (int32_t)dd64;
            const vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, dd, vl);
            const vbool32_t m_need = __riscv_vmand_mm_b32(m_prime, m_ge, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            const vbool32_t m_hit = __riscv_vmand_mm_b32(m_need, m_div0, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_hit, vl), vl);
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vl);
        const vbool32_t m_tag_m1 =
            __riscv_vmand_mm_b32(m_pos, __riscv_vmnot_m_b32(m_prime, vl), vl);

        vint32m1_t vtags = __riscv_vmerge_vxm_i32m1(vzero, 1, m_prime, vl);
        vtags = __riscv_vmerge_vxm_i32m1(vtags, -1, m_tag_m1, vl);
        __riscv_vsse32_v_i32m1((int32_t *)base_tags, byte_stride, vtags, vl);

        const size_t pcnt = __riscv_vcpop_m_b32(m_prime, vl);
        if (pcnt != 0) {
            const vint32m1_t packed = __riscv_vcompress_vm_i32m1(vx, m_prime, vl);
            const vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(packed, pcnt - 1, vl);
            int32_t tmp[1];
            __riscv_vse32_v_i32m1(tmp, vlast, 1);
            last_prime = (int)tmp[0];
            have_prime = 1;
        }

        t += (int)vl;
    }

    return have_prime ? last_prime : 0;
}
