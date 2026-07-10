/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0421
 * Dataset record id: teacher::codenet_09aec1fd6f321fe7_variant_a::grounded_direct_v1
 * sample_id: codenet_09aec1fd6f321fe7_variant_a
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
unsigned long long reduce_stride_gcd_and_sum(const long long *arr, int n, int stride, unsigned long long threshold, unsigned char *selected, long long *selected_sum) {
    int i = 0;
    unsigned long long g = 0;
    long long sum = 0;

    if (n <= 0 || stride <= 0) {
        if (selected_sum) {
            *selected_sum = 0;
        }
        return 0;
    }

    while (i < n) {
        long long v = arr[i * stride];
        unsigned long long abs_v = (v < 0) ? (unsigned long long)(-(v + 1)) + 1ULL : (unsigned long long)v;

        if (abs_v != 0ULL) {
            if (g == 0ULL) {
                g = abs_v;
            } else {
                unsigned long long a = g;
                unsigned long long b = abs_v;
                while (b != 0ULL) {
                    unsigned long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        if (selected) {
            if (abs_v >= threshold) {
                selected[i] = 1;
                sum += v;
            } else {
                selected[i] = 0;
            }
        }

        i++;
    }

    if (selected_sum) {
        *selected_sum = sum;
    }
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_stride_gcd_and_sum(const long long *arr,
                                             int n,
                                             int stride,
                                             unsigned long long threshold,
                                             unsigned char *selected,
                                             long long *selected_sum)
{
    if (n <= 0 || stride <= 0) {
        if (selected_sum) {
            *selected_sum = 0;
        }
        return 0ULL;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vuint64m1_t vg = __riscv_vmv_v_x_u64m1(0, vlmax);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    const ptrdiff_t byte_stride =
        (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vv;
        if (stride == 1) {
            vv = __riscv_vle64_v_i64m1((const int64_t *)(arr + i), vl);
        } else {
            const int64_t *base =
                (const int64_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
            vv = __riscv_vlse64_v_i64m1(base, byte_stride, vl);
        }

        vint64m1_t sign = __riscv_vsra_vx_i64m1(vv, 63, vl);
        vint64m1_t ax = __riscv_vxor_vv_i64m1(vv, sign, vl);
        vint64m1_t absbits = __riscv_vsub_vv_i64m1(ax, sign, vl);
        vuint64m1_t vabs = __riscv_vreinterpret_v_i64m1_u64m1(absbits);

        {
            vuint64m1_t a = vg;
            vuint64m1_t b = vabs;
            while (1) {
                vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                if (__riscv_vcpop_m_b64(active, vl) == 0) {
                    break;
                }
                vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u64m1(b, r, active, vl);
            }
            vg = a;
        }

        if (selected) {
            vbool64_t msel =
                __riscv_vmsgeu_vx_u64m1_b64(vabs, (uint64_t)threshold, vl);

            vuint8mf8_t vzero8 = __riscv_vmv_v_x_u8mf8(0, vl);
            __riscv_vse8_v_u8mf8((uint8_t *)(selected + i), vzero8, vl);
            vuint8mf8_t vone8 = __riscv_vmv_v_x_u8mf8(1, vl);
            __riscv_vse8_v_u8mf8_m(msel, (uint8_t *)(selected + i), vone8, vl);

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vsel = __riscv_vmerge_vvm_i64m1(vzero, vv, msel, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vsel, vl);
        }

        i += (int)vl;
    }

    long long sum = 0;
    if (selected) {
        int64_t sum_buf[vlmax];
        __riscv_vse64_v_i64m1(sum_buf, vsum, vlmax);
        for (size_t j = 0; j < vlmax; ++j) {
            sum += (long long)sum_buf[j];
        }
    }

    if (selected_sum) {
        *selected_sum = sum;
    }

    uint64_t g_buf[vlmax];
    __riscv_vse64_v_u64m1(g_buf, vg, vlmax);
    unsigned long long g = 0ULL;
    for (size_t j = 0; j < vlmax; ++j) {
        uint64_t v = g_buf[j];
        if (v != 0ULL) {
            if (g == 0ULL) {
                g = (unsigned long long)v;
            } else {
                unsigned long long a = g;
                unsigned long long b = (unsigned long long)v;
                while (b != 0ULL) {
                    unsigned long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
    }

    return g;
}
