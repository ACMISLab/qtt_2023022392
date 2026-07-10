/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4049
 * Dataset record id: teacher::codenet_9c03c6b2a560de7a_variant_a::grounded_direct_v1
 * sample_id: codenet_9c03c6b2a560de7a_variant_a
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
int stride_prime_reduce(const int *arr, int n, int stride, int *state) {
    if (arr == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        state[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int value = arr[i];
        int is_prime = (value >= 2);

        for (int d = 2; is_prime && d <= value / d; ++d) {
            if (value % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            state[i] = 1;
            total += value;
        } else if (value < 0) {
            state[i] = -1;
            total -= value;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_reduce(const int *arr, int n, int stride, int *state)
{
    if (arr == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(state + i, vz, vl);
        i += (int)vl;
    }

    const long byte_stride = (long)stride * (long)sizeof(int);
    const int count = (n + stride - 1) / stride;

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    const vint32m1_t vneg_one = __riscv_vmv_v_x_i32m1(-1, vl);

    for (int k = 0; k < count; k += (int)vl) {
        const unsigned rem = (unsigned)(count - k);
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        vint32m1_t v =
            __riscv_vlse32_v_i32m1_m(m_valid, arr + (long)k * (long)stride, byte_stride, vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);
        vbool32_t m_lt3 = __riscv_vmslt_vx_i32m1_b32(v, 3, vl);
        vbool32_t m_ge3 = __riscv_vmnot_m_b32(m_lt3, vl);
        vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(__riscv_vand_vx_i32m1(v, 1, vl), 1, vl);
        vbool32_t m_candidate = __riscv_vmor_mm_b32(m_eq2, __riscv_vmand_mm_b32(m_ge3, m_odd, vl), vl);
        vbool32_t m_prime = __riscv_vmand_mm_b32(m_candidate, m_valid, vl);
        vbool32_t m_active = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_eq2, vl), vl);

        for (int d = 3;; d += 2) {
            const int square = d * d;
            vbool32_t m_need = __riscv_vmand_mm_b32(
                m_active, __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(v, square, vl), vl), vl);

            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1_m(m_need, v, d, vl);
            vbool32_t m_div = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vrem, 0, vl), m_need, vl);
            vbool32_t m_keep = __riscv_vmnot_m_b32(m_div, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
            m_active = __riscv_vmand_mm_b32(m_active, m_keep, vl);
        }

        vbool32_t m_neg = __riscv_vmand_mm_b32(__riscv_vmslt_vx_i32m1_b32(v, 0, vl), m_valid, vl);

        vsum = __riscv_vadd_vv_i32m1_m(m_prime, vsum, v, vl);
        vsum = __riscv_vadd_vv_i32m1_m(m_neg, vsum, __riscv_vneg_v_i32m1(v, vl), vl);

        int *state_base = state + (long)k * (long)stride;
        __riscv_vsse32_v_i32m1_m(m_valid, state_base, byte_stride, vzero, vl);
        __riscv_vsse32_v_i32m1_m(m_prime, state_base, byte_stride, vone, vl);
        __riscv_vsse32_v_i32m1_m(m_neg, state_base, byte_stride, vneg_one, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
