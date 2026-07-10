/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0832
 * Dataset record id: teacher::codenet_130dffb0335c9d6d_variant_a::grounded_direct_v1
 * sample_id: codenet_130dffb0335c9d6d_variant_a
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
int mark_and_count_strided_primes(const int *values, int n, int stride, int *marks)
{
    if (values == 0 || marks == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = 0;
    for (int i = 0; i < n; ++i) {
        marks[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int x = *(values + i);
        if (x < 2) {
            continue;
        }

        int is_prime = 1;
        for (int d = 2; d <= x / d; ++d) {
            if (x % d == 0) {
                is_prime = 0;
                break;
            }
        }

        if (is_prime) {
            *(marks + i) = 1;
            count += 1;
        } else if (x > 1000) {
            *(marks + i) = -1;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_and_count_strided_primes(const int *values, int n, int stride, int *marks)
{
    if (values == 0 || marks == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)marks + i, vz, vl);
        i += (int)vl;
    }

    int strided_count = ((n - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)strided_count);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax);
    vint32m4_t vcount = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int k = 0; k < strided_count; k += (int)vlmax) {
        int rem = strided_count - k;
        vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);

        const int32_t *base = (const int32_t *)(values + (ptrdiff_t)k * (ptrdiff_t)stride);
        vint32m4_t vx = __riscv_vlse32_v_i32m4_m(m_act, base, byte_stride, vlmax);
        vx = __riscv_vmerge_vxm_i32m4(vx, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

        vbool8_t m_ge2 = __riscv_vmsge_vx_i32m4_b8(vx, 2, vlmax);
        vbool8_t m_prime = __riscv_vmand_mm_b8(m_ge2, m_act, vlmax);

        vint32m4_t vx_act = __riscv_vmerge_vxm_i32m4(vx, 0, __riscv_vmnot_m_b8(m_prime, vlmax), vlmax);
        vint32m1_t vinit0 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vmax_v = __riscv_vredmax_vs_i32m4_i32m1(vx_act, vinit0, vlmax);
        int32_t max_x = 0;
        __riscv_vse32_v_i32m1(&max_x, vmax_v, 1);

        for (int d = 2; (int64_t)d * (int64_t)d <= (int64_t)max_x; ++d) {
            int32_t dd = (int32_t)(d * d);
            vbool8_t need = __riscv_vmand_mm_b8(
                m_prime, __riscv_vmsge_vx_i32m4_b8(vx, dd, vlmax), vlmax);
            if (__riscv_vcpop_m_b8(need, vlmax) == 0) {
                break;
            }

            vint32m4_t vrem = __riscv_vrem_vx_i32m4(vx, d, vlmax);
            vbool8_t div0 = __riscv_vmseq_vx_i32m4_b8(vrem, 0, vlmax);
            vbool8_t mdiv = __riscv_vmand_mm_b8(div0, need, vlmax);
            m_prime = __riscv_vmand_mm_b8(m_prime, __riscv_vmnot_m_b8(mdiv, vlmax), vlmax);

            if (__riscv_vcpop_m_b8(m_prime, vlmax) == 0) {
                break;
            }
        }

        vint32m4_t vmark = vzero32;
        vmark = __riscv_vmerge_vxm_i32m4(vmark, 1, m_prime, vlmax);

        vbool8_t m_gt1000 = __riscv_vmsgt_vx_i32m4_b8(vx, 1000, vlmax);
        vbool8_t m_comp = __riscv_vmand_mm_b8(m_ge2, __riscv_vmnot_m_b8(m_prime, vlmax), vlmax);
        vbool8_t m_neg1 = __riscv_vmand_mm_b8(m_comp, m_gt1000, vlmax);
        vmark = __riscv_vmerge_vxm_i32m4(vmark, -1, m_neg1, vlmax);

        size_t chunk = (rem < (int)vlmax) ? (size_t)rem : vlmax;
        __riscv_vsse32_v_i32m4((int32_t *)marks + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vmark, chunk);

        vint32m4_t vprime1 = __riscv_vmerge_vxm_i32m4(vzero32, 1, m_prime, vlmax);
        vcount = __riscv_vadd_vv_i32m4(vcount, vprime1, vlmax);
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vcount, vzero1, vlmax);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vsum, 1);
    return (int)out;
}
