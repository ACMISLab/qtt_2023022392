/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4658
 * Dataset record id: teacher::codenet_b44ee6d068ace41e_variant_a::grounded_direct_v1
 * sample_id: codenet_b44ee6d068ace41e_variant_a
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
int segmented_prime_stride_reduce(const int *input, int n, int stride, int clamp, int *isprime) {
    if (!input || !isprime || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        isprime[i] = 1;
    }
    isprime[0] = 0;
    if (n > 1) {
        isprime[1] = 0;
    }

    for (int i = 2; i <= (n - 1) / i; ++i) {
        if (isprime[i]) {
            int j = i + i;
            while (j < n) {
                isprime[j] = 0;
                j += i;
            }
        }
    }

    int total = 0;
    for (int lane = 0; lane < stride; ++lane) {
        int partial = 0;
        for (int idx = lane; idx < n; idx += stride) {
            if (isprime[idx]) {
                int v = *(input + idx);
                if (v > clamp) {
                    v = clamp;
                } else if (v < -clamp) {
                    v = -clamp;
                }
                partial += v;
            } else if (partial > 0) {
                total += partial;
                partial = 0;
            }
        }
        if (partial > 0) {
            total += partial;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int segmented_prime_stride_reduce(const int *input, int n, int stride, int clamp, int *isprime)
{
    if (!input || !isprime || n <= 0 || stride <= 0) {
        return 0;
    }

    size_t vlmax_init = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax_init);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(isprime + i, vone, vl);
        i += (int)vl;
    }
    isprime[0] = 0;
    if (n > 1) {
        isprime[1] = 0;
    }

    for (int i = 2; i <= (n - 1) / i; ++i) {
        if (isprime[i]) {
            int j = i + i;
            while (j < n) {
                isprime[j] = 0;
                j += i;
            }
        }
    }

    int total = 0;
    int low = -clamp;

    const size_t n_u = (size_t)n;
    const size_t stride_u = (size_t)stride;

    for (int lane0 = 0; lane0 < stride; ) {
        const size_t lanes_left = (size_t)(stride - lane0);
        const size_t vl = __riscv_vsetvl_e32m1(lanes_left);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vpartial = vzero;
        vint32m1_t vtot = vzero;

        for (size_t row = 0; ; ++row) {
            const size_t base = row * stride_u + (size_t)lane0;
            if (base >= n_u) {
                break;
            }

            const uint32_t rem = (uint32_t)(n_u - base);
            const vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

            const vint32m1_t vflag = __riscv_vle32_v_i32m1_m(m_act, isprime + base, vl);
            vbool32_t m_prime = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, m_act, vl);

            vint32m1_t vin = __riscv_vle32_v_i32m1_m(m_act, input + base, vl);
            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vin, clamp, vl);
            vin = __riscv_vmerge_vxm_i32m1(vin, clamp, m_hi, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vin, low, vl);
            vin = __riscv_vmerge_vxm_i32m1(vin, low, m_lo, vl);

            const vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vin, m_prime, vl);
            vpartial = __riscv_vadd_vv_i32m1(vpartial, vadd, vl);

            const vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vpartial, 0, vl);
            const vbool32_t m_nonprime = __riscv_vmnot_m_b32(m_prime, vl);
            vbool32_t m_flush = __riscv_vmand_mm_b32(m_nonprime, m_pos, vl);
            m_flush = __riscv_vmand_mm_b32(m_flush, m_act, vl);

            const vint32m1_t vflush = __riscv_vmerge_vvm_i32m1(vzero, vpartial, m_flush, vl);
            vtot = __riscv_vadd_vv_i32m1(vtot, vflush, vl);
            vpartial = __riscv_vmerge_vxm_i32m1(vpartial, 0, m_flush, vl);
        }

        const vbool32_t m_pos_end = __riscv_vmsgt_vx_i32m1_b32(vpartial, 0, vl);
        const vint32m1_t vflush_end = __riscv_vmerge_vvm_i32m1(vzero, vpartial, m_pos_end, vl);
        vtot = __riscv_vadd_vv_i32m1(vtot, vflush_end, vl);

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtot, vzero, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vred);

        lane0 += (int)vl;
    }

    return total;
}
