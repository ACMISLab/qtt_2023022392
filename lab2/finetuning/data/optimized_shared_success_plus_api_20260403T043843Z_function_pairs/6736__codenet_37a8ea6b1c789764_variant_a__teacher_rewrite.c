/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6736
 * Dataset record id: teacher::codenet_37a8ea6b1c789764_variant_a::grounded_direct_v1
 * sample_id: codenet_37a8ea6b1c789764_variant_a
 * split: val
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
int stride_conditional_gcd_reduce(const int *x, int n, int stride, int threshold, int *gcd_out) {
    if (x == 0 || gcd_out == 0 || n <= 0 || stride <= 0) {
        if (gcd_out != 0) {
            *gcd_out = 0;
        }
        return 0;
    }

    long long gate = (long long)threshold;
    if (gate < 0) {
        gate = -gate;
    }

    int i = 0;
    int g = 0;
    int sum = 0;

    while (i < n) {
        int raw = *(x + i);
        long long mag = (long long)raw;
        if (mag < 0) {
            mag = -mag;
        }

        if (mag >= gate && mag != 0) {
            int v = (mag > 2147483647LL) ? 2147483647 : (int)mag;

            if (g == 0) {
                g = v;
            } else {
                int big = (g > v) ? g : v;
                int small = (g > v) ? v : g;

                while (small != 0) {
                    int r = big % small;
                    big = small;
                    small = r;
                }
                g = big;
            }

            sum += raw;
        } else if ((raw & 1) == 0) {
            sum += raw / 2;
        } else {
            sum -= raw;
        }

        i += stride;
    }

    *gcd_out = g;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_gcd_reduce(const int *x, int n, int stride, int threshold, int *gcd_out)
{
    if (x == 0 || gcd_out == 0 || n <= 0 || stride <= 0) {
        if (gcd_out != 0) {
            *gcd_out = 0;
        }
        return 0;
    }

    long long gate = (long long)threshold;
    if (gate < 0) {
        gate = -gate;
    }

    int g = 0;
    {
        int i = 0;
        while (i < n) {
            int raw = *(x + i);
            long long mag = (long long)raw;
            if (mag < 0) {
                mag = -mag;
            }

            if (mag >= gate && mag != 0) {
                int v = (mag > 2147483647LL) ? 2147483647 : (int)mag;

                if (g == 0) {
                    g = v;
                } else {
                    int big = (g > v) ? g : v;
                    int small = (g > v) ? v : g;

                    while (small != 0) {
                        int r = big % small;
                        big = small;
                        small = r;
                    }
                    g = big;
                }
            }

            i += stride;
        }
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        const int *p = x + (ptrdiff_t)j * (ptrdiff_t)stride;

        vint32m1_t vraw = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);

        vint64m2_t vraw64 = __riscv_vsext_vf2_i64m2(vraw, vl);
        vint64m2_t vsign = __riscv_vsra_vx_i64m2(vraw64, 63, vl);
        vint64m2_t vx = __riscv_vxor_vv_i64m2(vraw64, vsign, vl);
        vint64m2_t vabs = __riscv_vsub_vv_i64m2(vx, vsign, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i64m2_b32(vabs, gate, vl);
        vbool32_t m_ne0 = __riscv_vmsne_vx_i64m2_b32(vabs, 0, vl);
        vbool32_t m1 = __riscv_vmand_mm_b32(m_ge, m_ne0, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vraw, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);

        vbool32_t m_not1 = __riscv_vmnot_m_b32(m1, vl);
        vbool32_t m_even_not1 = __riscv_vmand_mm_b32(meven, m_not1, vl);
        vbool32_t m_odd_not1 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(meven, vl), m_not1, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vraw, 1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vraw, vl);

        vsum = __riscv_vadd_vv_i32m1_m(m1, vsum, vraw, vl);
        vsum = __riscv_vadd_vv_i32m1_m(m_even_not1, vsum, vhalf, vl);
        vsum = __riscv_vadd_vv_i32m1_m(m_odd_not1, vsum, vneg, vl);

        j += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    *gcd_out = g;
    return sum;
}
