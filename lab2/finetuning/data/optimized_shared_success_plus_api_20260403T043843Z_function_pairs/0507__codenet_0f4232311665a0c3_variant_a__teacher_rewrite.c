/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0507
 * Dataset record id: teacher::codenet_0f4232311665a0c3_variant_a::grounded_direct_v1
 * sample_id: codenet_0f4232311665a0c3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int strided_remainder_prefix(const int *data, int *prefix, int n, int stride, int step_cap)
{
    if (data == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (step_cap < 1) {
        step_cap = 1;
    }

    int i = 0;
    int total = 0;

    while (i + 1 < n) {
        int m = data[i * stride];
        int a = data[(i + 1) * stride];

        if (m < 0) {
            m = -m;
        }
        if (a < 0) {
            a = -a;
        }

        int stats[2] = {0, 0};

        while (a > 0 && stats[1] < step_cap) {
            int q = m / a;
            int rem = m - q * a;
            m = a;
            a = rem;

            stats[0] += q;
            stats[1] += 1;
        }

        if ((stats[1] & 1) == 0) {
            total += m;
        } else {
            total -= m;
        }

        if (stats[0] > step_cap) {
            total += stats[0] - step_cap;
        }

        prefix[i] = total;
        i++;
    }

    prefix[n - 1] = total;
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_remainder_prefix(const int *data, int *prefix, int n, int stride, int step_cap)
{
    if (data == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (step_cap < 1) {
        step_cap = 1;
    }

    int total = 0;
    int count = n - 1;

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        int delta_buf[vl];

        for (size_t lane = 0; lane < vl; ++lane) {
            int idx = i + (int)lane;

            int m = data[idx * stride];
            int a = data[(idx + 1) * stride];

            if (m < 0) {
                m = -m;
            }
            if (a < 0) {
                a = -a;
            }

            int stats0 = 0;
            int stats1 = 0;

            while (a > 0 && stats1 < step_cap) {
                int q = m / a;
                int rem = m - q * a;
                m = a;
                a = rem;

                stats0 += q;
                stats1 += 1;
            }

            int delta = ((stats1 & 1) == 0) ? m : -m;
            if (stats0 > step_cap) {
                delta += stats0 - step_cap;
            }
            delta_buf[lane] = delta;
        }

        vint32m1_t vdelta = __riscv_vle32_v_i32m1(delta_buf, vl);
        vint32m1_t vscan = vdelta;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (size_t step = 1; step < vl; step <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, step, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
        }

        vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(total, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vscan, vtotal, vl);
        __riscv_vse32_v_i32m1(prefix + i, vout, vl);

        total = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vout, vl - 1, vl));
        i += (int)vl;
    }

    prefix[n - 1] = total;
    return total;
}
