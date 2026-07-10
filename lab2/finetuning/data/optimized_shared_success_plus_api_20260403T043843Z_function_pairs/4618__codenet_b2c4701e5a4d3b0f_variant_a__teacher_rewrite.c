/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4618
 * Dataset record id: teacher::codenet_b2c4701e5a4d3b0f_variant_a::grounded_direct_v1
 * sample_id: codenet_b2c4701e5a4d3b0f_variant_a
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
int rebalance_debt_lanes(int *balances, const int *payments, int n, int rounds, int stride)
{
    long long total = 0;

    if (balances == 0 || payments == 0 || n <= 0 || rounds <= 0 || stride <= 0) {
        return 0;
    }

    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < n; i += stride) {
            int *b_ptr = balances + i;
            const int *p_ptr = payments + i;
            long long next = *b_ptr;

            next += (next * 5) / 100;
            next -= *p_ptr;
            if (next < 0) {
                next = 0;
            }

            {
                int rem = (int)(next % 1000);
                if (rem != 0) {
                    next += 1000 - rem;
                }
            }

            if (((r + i) & 1) && next >= 3000) {
                next -= 1000;
            }

            *b_ptr = (int)next;
        }
    }

    for (int i = 0; i < n; i += stride) {
        total += balances[i];
        if (total > 2147483000LL) {
            total -= 2147483000LL;
        }
    }

    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_debt_lanes(int *balances, const int *payments, int n, int rounds, int stride)
{
    long long total = 0;

    if (balances == 0 || payments == 0 || n <= 0 || rounds <= 0 || stride <= 0) {
        return 0;
    }

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int stride_odd = (stride & 1);

    for (int r = 0; r < rounds; ++r) {
        const int rpar = (r & 1);

        for (int k = 0; k < count;) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            const ptrdiff_t offset = (ptrdiff_t)k * (ptrdiff_t)stride;

            const vint32m1_t vb =
                __riscv_vlse32_v_i32m1((const int32_t *)(balances + offset), byte_stride, vl);
            const vint32m1_t vp =
                __riscv_vlse32_v_i32m1((const int32_t *)(payments + offset), byte_stride, vl);

            vint64m2_t vnext = __riscv_vwadd_vx_i64m2(vb, 0, vl);
            vnext = __riscv_vmul_vx_i64m2(vnext, 105LL, vl);
            vnext = __riscv_vdiv_vx_i64m2(vnext, 100LL, vl);

            const vint64m2_t vp64 = __riscv_vwadd_vx_i64m2(vp, 0, vl);
            vnext = __riscv_vsub_vv_i64m2(vnext, vp64, vl);
            vnext = __riscv_vmax_vx_i64m2(vnext, 0LL, vl);

            const vint64m2_t vrem = __riscv_vrem_vx_i64m2(vnext, 1000LL, vl);
            const vbool32_t m_rem = __riscv_vmsne_vx_i64m2_b32(vrem, 0LL, vl);
            const vint64m2_t vadd = __riscv_vrsub_vx_i64m2(vrem, 1000LL, vl);
            vnext = __riscv_vadd_vv_i64m2_m(m_rem, vnext, vadd, vl);

            vbool32_t m_odd;
            if (!stride_odd) {
                m_odd = rpar ? __riscv_vmset_m_b32(vl) : __riscv_vmclr_m_b32(vl);
            } else {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vk, 1u, vl);
                vpar = __riscv_vxor_vx_u32m1(vpar, (uint32_t)rpar, vl);
                m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);
            }

            const vbool32_t m_ge3000 = __riscv_vmsge_vx_i64m2_b32(vnext, 3000LL, vl);
            const vbool32_t m_sub = __riscv_vmand_mm_b32(m_odd, m_ge3000, vl);
            vnext = __riscv_vadd_vx_i64m2_m(m_sub, vnext, -1000LL, vl);

            const vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(vnext, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(balances + offset), byte_stride, vout, vl);

            k += (int)vl;
        }
    }

    for (int i = 0; i < n; i += stride) {
        total += (long long)balances[i];
        if (total > 2147483000LL) {
            total -= 2147483000LL;
        }
    }

    return (int)total;
}
