/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4167
 * Dataset record id: teacher::codenet_a01a69e3a5f2ccac_variant_a::grounded_direct_v1
 * sample_id: codenet_a01a69e3a5f2ccac_variant_a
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
int periodic_gate_reduce(const int *src, int n, int stride, int threshold, unsigned char *gate) {
    if (src == 0 || gate == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        gate[i] = 0;
    }

    for (int period = 2; period <= n / period; ++period) {
        int rise = src[period - 1] - src[period - 2];
        if (rise > threshold) {
            for (int pos = period + period - 1; pos < n; pos += period) {
                gate[pos] = 1;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; i += stride) {
        int v = *(src + i);
        if (gate[i] == 0) {
            sum += v;
        } else if (v > threshold) {
            sum += threshold;
        } else {
            sum -= (threshold - v);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int periodic_gate_reduce(const int *src, int n, int stride, int threshold, unsigned char *gate)
{
    if (src == 0 || gate == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        gate[i] = 0;
    }

    for (int period = 2; period <= n / period; ++period) {
        int rise = src[period - 1] - src[period - 2];
        if (rise > threshold) {
            for (int pos = period + period - 1; pos < n; pos += period) {
                gate[pos] = 1;
            }
        }
    }

    int sum = 0;
    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)((long)stride * (long)sizeof(int));
    ptrdiff_t gate_stride = (ptrdiff_t)stride;

    if (count <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *psrc = src + (long)k * (long)stride;
        const unsigned char *pgate = gate + (long)k * (long)stride;

        vint32m1_t vv = __riscv_vlse32_v_i32m1(psrc, byte_stride, vl);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vl);
        vint32m1_t v_minus_thr = __riscv_vsub_vx_i32m1(vv, threshold, vl);
        vint32m1_t v_gated = __riscv_vmerge_vxm_i32m1(v_minus_thr, threshold, gt, vl);

        vuint8mf4_t vgate = __riscv_vlse8_v_u8mf4((const uint8_t *)pgate, gate_stride, vl);
        vbool32_t gate_zero = __riscv_vmseq_vx_u8mf4_b32(vgate, 0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(v_gated, vv, gate_zero, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);
        k += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    sum = __riscv_vmv_x_s_i32m1_i32(vsum);
    return sum;
}
