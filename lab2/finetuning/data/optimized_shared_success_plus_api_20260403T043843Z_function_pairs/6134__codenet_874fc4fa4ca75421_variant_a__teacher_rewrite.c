/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6134
 * Dataset record id: teacher::codenet_874fc4fa4ca75421_variant_a::whitelist_strict_v1
 * sample_id: codenet_874fc4fa4ca75421_variant_a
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
int mark_spike_multiples_reduce(const int *src, int n, int stride, int spike_limit, unsigned char *masked, int *running_sum) {
    if (!src || !masked || !running_sum || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        masked[i] = 0;
        running_sum[i] = 0;
    }

    for (int i = 1; i < n; ++i) {
        int prev = src[(i - 1) * stride];
        int curr = src[i * stride];
        int diff = curr - prev;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff > spike_limit) {
            for (int j = i + i; j < n; j += i) {
                masked[j] = 1;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        int v = src[i * stride];
        if (!masked[i]) {
            if (v >= 0) {
                total += v;
            } else {
                total += v / 2;
            }
        } else if (v > 0) {
            total -= v / 4;
        }
        running_sum[i] = total;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_spike_multiples_reduce(const int *src, int n, int stride, int spike_limit, unsigned char *masked, int *running_sum)
{
    if (!src || !masked || !running_sum || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(masked + i, vzero, vl);
        i += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        int prev = src[(i - 1) * stride];
        int curr = src[i * stride];
        int diff = curr - prev;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff > spike_limit) {
            for (int j = i + i; j < n; j += i) {
                masked[j] = 1;
            }
        }
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(src + (ptrdiff_t)i * stride), byte_stride, vl);

        vl = __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vflag = __riscv_vle8_v_u8mf4(masked + i, vl);
        vbool32_t m_unmasked = __riscv_vmseq_vx_u8mf4_b32(vflag, 0, vl);

        vl = __riscv_vsetvl_e32m1(vl);
        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_gt0 = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);

        vbool32_t m_masked = __riscv_vmnot_m_b32(m_unmasked, vl);
        vbool32_t m_unmasked_ge0 = __riscv_vmand_mm_b32(m_unmasked, m_ge0, vl);
        vbool32_t m_unmasked_lt0 = __riscv_vmand_mm_b32(m_unmasked, m_lt0, vl);
        vbool32_t m_masked_gt0 = __riscv_vmand_mm_b32(m_masked, m_gt0, vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vcontrib = __riscv_vadd_vv_i32m1_m(m_unmasked_ge0, vcontrib, vs, vl);

        vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vs, 2, vl);
        vcontrib = __riscv_vadd_vv_i32m1_m(m_unmasked_lt0, vcontrib, vhalf, vl);

        vint32m1_t vq = __riscv_vdiv_vx_i32m1(vs, 4, vl);
        vint32m1_t vnegq = __riscv_vneg_v_i32m1(vq, vl);
        vcontrib = __riscv_vadd_vv_i32m1_m(m_masked_gt0, vcontrib, vnegq, vl);

        vint32m1_t pref = vcontrib;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t slid = __riscv_vslideup_vx_i32m1(vzero, pref, shift, vl);
            pref = __riscv_vadd_vv_i32m1(pref, slid, vl);
        }

        vint32m1_t vout = __riscv_vadd_vx_i32m1(pref, total, vl);
        __riscv_vse32_v_i32m1(running_sum + i, vout, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, (size_t)(vl - 1), vl);
        total = __riscv_vmv_x_s_i32m1_i32(vlast);
        i += (int)vl;
    }

    return total;
}
