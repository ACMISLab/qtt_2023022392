/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7100
 * Dataset record id: teacher::codenet_ce4a3f304f786d08_variant_a::grounded_direct_v1
 * sample_id: codenet_ce4a3f304f786d08_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_common_divisor_reduce(const int *x, const int *y, int length, int stride, int *bins, int bin_count) {
    if (x == 0 || y == 0 || bins == 0 || length <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    int total_score = 0;
    for (int i = 0; i < length; i += stride) {
        int a = x[i];
        int b = y[i];

        if (a < 0) a = -a;
        if (b < 0) b = -b;

        if (a == 0 || b == 0) {
            bins[(i / stride) % bin_count] += 0;
            continue;
        }

        while (b != 0) {
            int t = a % b;
            a = b;
            b = t;
        }
        int g = a;

        int divisor_sum = 0;
        for (int d = 1; d * d <= g; ++d) {
            if (g % d == 0) {
                divisor_sum += d;
                if (d != g / d) {
                    divisor_sum += g / d;
                }
            }
        }

        total_score += divisor_sum;
        int slot = (g + (i / stride)) % bin_count;
        bins[slot] += divisor_sum;

        if ((g & 1) == 0) {
            bins[slot] += g;
        } else if (g > 1) {
            bins[slot] -= g / 2;
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_common_divisor_reduce(const int *x, const int *y, int length, int stride, int *bins, int bin_count)
{
    if (x == 0 || y == 0 || bins == 0 || length <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    int total_score = 0;
    int logical_i = 0;
    for (int i = 0; i < length; i += stride, ++logical_i) {
        int a = x[i];
        int b = y[i];

        if (a < 0) a = -a;
        if (b < 0) b = -b;

        if (a == 0 || b == 0) {
            continue;
        }

        while (b != 0) {
            int t = a % b;
            a = b;
            b = t;
        }
        int g = a;

        int divisor_sum = 0;
        if (g > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)256);
            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t vacc = vzero;
            vuint32m1_t vg = __riscv_vmv_v_x_u32m1((uint32_t)g, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            for (int d = 1; (long long)d * (long long)d <= (long long)g; d += (int)vl) {
                vuint32m1_t vd = __riscv_vadd_vx_u32m1(vid, (uint32_t)d, vl);
                vuint32m1_t vdd = __riscv_vmul_vv_u32m1(vd, vd, vl);

                vbool32_t m_bound = __riscv_vmsleu_vx_u32m1_b32(vdd, (uint32_t)g, vl);
                vuint32m1_t vbound = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_bound, vl);

                vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vg, vd, vl);
                vbool32_t m_div0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
                vuint32m1_t vdiv0 = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_div0, vl);
                vuint32m1_t vactive = __riscv_vmul_vv_u32m1(vbound, vdiv0, vl);

                vuint32m1_t vq = __riscv_vdivu_vv_u32m1(vg, vd, vl);
                vbool32_t m_neq = __riscv_vmsne_vv_u32m1_b32(vq, vd, vl);
                vuint32m1_t vneq = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_neq, vl);
                vuint32m1_t vactiveq = __riscv_vmul_vv_u32m1(vactive, vneq, vl);

                vuint32m1_t vadd_d = __riscv_vmul_vv_u32m1(vactive, vd, vl);
                vuint32m1_t vadd_q = __riscv_vmul_vv_u32m1(vactiveq, vq, vl);
                vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vadd_vv_u32m1(vadd_d, vadd_q, vl), vl);
            }

            vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vl);
            uint32_t sum_buf[1];
            __riscv_vse32_v_u32m1(sum_buf, vsum, 1);
            divisor_sum = (int)sum_buf[0];
        }

        total_score += divisor_sum;
        int slot = (g + logical_i) % bin_count;
        bins[slot] += divisor_sum;

        if ((g & 1) == 0) {
            bins[slot] += g;
        } else if (g > 1) {
            bins[slot] -= g / 2;
        }
    }

    return total_score;
}
