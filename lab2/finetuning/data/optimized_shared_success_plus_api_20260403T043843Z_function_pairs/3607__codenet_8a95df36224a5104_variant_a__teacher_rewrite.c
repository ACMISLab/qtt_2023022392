/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3607
 * Dataset record id: teacher::codenet_8a95df36224a5104_variant_a::grounded_direct_v1
 * sample_id: codenet_8a95df36224a5104_variant_a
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
int stride_window_reduce(const int *a, int n, int stride, int bound)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    int g = 0;
    int penalty = 0;

    while (i < n) {
        int v = *(a + i);
        long long t = (long long)v;
        if (t < 0) {
            t = -t;
        }
        int mag = (t > 2147483647LL) ? 2147483647 : (int)t;

        if (mag != 0) {
            if (g == 0) {
                g = mag;
            } else {
                int high = (g > mag) ? g : mag;
                int low = (g > mag) ? mag : g;

                while (low != 0 && high != low) {
                    int gap = high - low;
                    if (gap < low) {
                        high = low;
                        low = gap;
                    } else {
                        high = gap;
                    }
                }
                g = (low == 0) ? high : low;
            }
        }

        if (v > bound) {
            penalty += v - bound;
        } else if (v < -bound) {
            penalty += -bound - v;
        }

        i += stride;
    }

    return g + penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_window_reduce(const int *a, int n, int stride, int bound)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int count = 1 + (n - 1) / stride;

    int g = 0;
    for (int k = 0; k < count; ++k) {
        int v = *(a + (ptrdiff_t)k * (ptrdiff_t)stride);
        long long t = (long long)v;
        if (t < 0) {
            t = -t;
        }
        int mag = (t > 2147483647LL) ? 2147483647 : (int)t;

        if (mag != 0) {
            if (g == 0) {
                g = mag;
            } else {
                int x = g;
                int y = mag;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }
        }
    }

    const int neg_bound = -bound;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int32_t *base = (const int32_t *)(a + (ptrdiff_t)k * (ptrdiff_t)stride);

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v, bound, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v, neg_bound, vl);

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t delta_hi = __riscv_vsub_vx_i32m1(v, bound, vl);
        delta_hi = __riscv_vmerge_vvm_i32m1(z, delta_hi, m_hi, vl);

        vint32m1_t vnb = __riscv_vmv_v_x_i32m1(neg_bound, vl);
        vint32m1_t delta_lo = __riscv_vsub_vv_i32m1(vnb, v, vl);
        delta_lo = __riscv_vmerge_vvm_i32m1(z, delta_lo, m_lo, vl);

        vint32m1_t delta = __riscv_vadd_vv_i32m1(delta_hi, delta_lo, vl);
        vint64m2_t delta64 = __riscv_vwadd_vx_i64m2(delta, 0, vl);
        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, delta64, vl);

        k += (int)vl;
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    (void)__riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int penalty = (int)__riscv_vmv_x_s_i64m1_i64(red);

    return g + penalty;
}
