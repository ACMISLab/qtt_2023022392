/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3185
 * Dataset record id: teacher::codenet_78b5363a0ead51ae_variant_a::grounded_direct_v1
 * sample_id: codenet_78b5363a0ead51ae_variant_a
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
int reduce_by_prime_mask(const int *src, int n, int stride, int *composite) {
    if (src == 0 || composite == 0 || n <= 2 || stride <= 0) {
        return 0;
    }

    composite[0] = 1;
    composite[1] = 1;
    for (int i = 2; i < n; ++i) {
        composite[i] = 0;
    }

    for (int i = 2; i <= n / i; ++i) {
        if (!composite[i]) {
            for (int j = i * i; j < n; j += i) {
                composite[j] = 1;
            }
        }
    }

    long long acc = 0;
    for (int base = 0; base < n; base += stride) {
        int end = base + stride;
        if (end > n) {
            end = n;
        }

        int block = 0;
        for (int k = base; k < end; ++k) {
            const int *p = src + k;
            if (!composite[k]) {
                block += *p;
            } else if (*p > 0) {
                block -= *p / 2;
            }
        }

        if (block >= 0) {
            acc += block;
        } else {
            acc += block / 2;
        }
    }

    return (int)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_by_prime_mask(const int *src, int n, int stride, int *composite)
{
    if (src == 0 || composite == 0 || n <= 2 || stride <= 0) {
        return 0;
    }

    composite[0] = 1;
    composite[1] = 1;
    for (int i = 2; i < n; ++i) {
        composite[i] = 0;
    }

    for (int i = 2; i <= n / i; ++i) {
        if (!composite[i]) {
            for (int j = i * i; j < n; j += i) {
                composite[j] = 1;
            }
        }
    }

    long long acc = 0;
    for (int base = 0; base < n; base += stride) {
        int end = base + stride;
        if (end > n) {
            end = n;
        }

        int len = end - base;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int k = base;
        for (; k + (int)vlmax <= end; k += (int)vlmax) {
            size_t vl = vlmax;
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + k), vl);
            vint32m1_t vcmp = __riscv_vle32_v_i32m1((const int32_t *)(composite + k), vl);

            vbool32_t m_prime = __riscv_vmseq_vx_i32m1_b32(vcmp, 0, vl);
            vbool32_t m_comp = __riscv_vmsne_vx_i32m1_b32(vcmp, 0, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vsrc, 0, vl);
            vbool32_t m_comp_pos = __riscv_vmand_mm_b32(m_comp, m_pos, vl);

            vint64m2_t vsrc64 = __riscv_vwcvt_x_x_v_i64m2(vsrc, vl);
            vacc = __riscv_vadd_vv_i64m2_m(m_prime, vacc, vsrc64, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vsrc, 1, vl);
            vint32m1_t vneg_half = __riscv_vneg_v_i32m1(vhalf, vl);
            vint64m2_t vneg_half64 = __riscv_vwcvt_x_x_v_i64m2(vneg_half, vl);
            vacc = __riscv_vadd_vv_i64m2_m(m_comp_pos, vacc, vneg_half64, vl);
        }
        if (k < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - k));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + k), vl);
            vint32m1_t vcmp = __riscv_vle32_v_i32m1((const int32_t *)(composite + k), vl);

            vbool32_t m_prime = __riscv_vmseq_vx_i32m1_b32(vcmp, 0, vl);
            vbool32_t m_comp = __riscv_vmsne_vx_i32m1_b32(vcmp, 0, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vsrc, 0, vl);
            vbool32_t m_comp_pos = __riscv_vmand_mm_b32(m_comp, m_pos, vl);

            vint64m2_t vsrc64 = __riscv_vwcvt_x_x_v_i64m2(vsrc, vl);
            vacc = __riscv_vadd_vv_i64m2_m(m_prime, vacc, vsrc64, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vsrc, 1, vl);
            vint32m1_t vneg_half = __riscv_vneg_v_i32m1(vhalf, vl);
            vint64m2_t vneg_half64 = __riscv_vwcvt_x_x_v_i64m2(vneg_half, vl);
            vacc = __riscv_vadd_vv_i64m2_m(m_comp_pos, vacc, vneg_half64, vl);
        }

        size_t vl1 = __riscv_vsetvl_e64m1(1);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        long block_sum;
        __riscv_vse64_v_i64m1(&block_sum, vred, vl1);

        if (block_sum >= 0) {
            acc += (long long)block_sum;
        } else {
            acc += (long long)(block_sum / 2);
        }
    }

    return (int)acc;
}
