/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1141
 * Dataset record id: teacher::codenet_289711bd13c5cdd6_variant_a::grounded_direct_v1
 * sample_id: codenet_289711bd13c5cdd6_variant_a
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
int digit_stride_adjust_reduce(int *arr, int n, int stride, int threshold)
{
    int i = 0;
    unsigned int max_abs = 0u;

    while (i < n) {
        int v = arr[i * stride];
        unsigned int abs_v = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
        if (abs_v > max_abs) {
            max_abs = abs_v;
        }
        i++;
    }

    unsigned int place = 1u;
    int total = 0;

    while (place <= max_abs && place != 0u) {
        int pass_delta = 0;
        i = 0;

        while (i < n) {
            int *p = arr + i * stride;
            int v = *p;
            unsigned int abs_v = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
            int digit = (int)((abs_v / place) % 10u);

            if (digit >= threshold) {
                *p = v - digit;
                pass_delta += digit;
            } else {
                *p = v + (int)place;
                pass_delta -= digit;
            }

            i++;
        }

        total += pass_delta;
        if (place > max_abs / 10u) {
            break;
        }
        place *= 10u;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_stride_adjust_reduce(int *arr, int n, int stride, int threshold)
{
    if (n <= 0) {
        return 0;
    }

    if (stride == 0) {
        int v0 = arr[0];
        unsigned int max_abs = (v0 < 0) ? (unsigned int)(-(v0 + 1)) + 1u : (unsigned int)v0;

        unsigned int place = 1u;
        int total = 0;
        while (place <= max_abs && place != 0u) {
            int pass_delta = 0;
            for (int i = 0; i < n; ++i) {
                int *p = arr;
                int v = *p;
                unsigned int abs_v = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                int digit = (int)((abs_v / place) % 10u);

                if (digit >= threshold) {
                    *p = v - digit;
                    pass_delta += digit;
                } else {
                    *p = v + (int)place;
                    pass_delta -= digit;
                }
            }

            total += pass_delta;
            if (place > max_abs / 10u) {
                break;
            }
            place *= 10u;
        }
        return total;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    const int vl_i = (int)vl;

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
    vuint32m1_t vmax = vzero;

    unsigned int max_abs = 0u;
    int i = 0;
    for (; i + vl_i <= n; i += vl_i) {
        const uint32_t *base = (const uint32_t *)(arr + i * stride);
        vuint32m1_t v = __riscv_vlse32_v_u32m1(base, byte_stride, vl);
        vuint32m1_t signbit = __riscv_vsrl_vx_u32m1(v, 31, vl);
        vuint32m1_t signmask = __riscv_vsub_vv_u32m1(vzero, signbit, vl);
        vuint32m1_t x = __riscv_vxor_vv_u32m1(v, signmask, vl);
        vuint32m1_t vabs = __riscv_vsub_vv_u32m1(x, signmask, vl);
        vmax = __riscv_vmaxu_vv_u32m1(vmax, vabs, vl);
    }

    for (; i < n; ++i) {
        int v = arr[i * stride];
        unsigned int abs_v = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
        if (abs_v > max_abs) {
            max_abs = abs_v;
        }
    }

    vuint32m1_t vmax_init = __riscv_vmv_v_x_u32m1((uint32_t)max_abs, vl);
    vuint32m1_t vmax_red = __riscv_vredmaxu_vs_u32m1_u32m1(vmax, vmax_init, vl);
    uint32_t tmp_max;
    __riscv_vse32_v_u32m1(&tmp_max, vmax_red, (size_t)1);
    max_abs = (unsigned int)tmp_max;

    unsigned int place = 1u;
    int total = 0;

    while (place <= max_abs && place != 0u) {
        int pass_delta_tail = 0;
        vuint32m1_t vacc = vzero;

        i = 0;
        if (threshold <= 0) {
            for (; i + vl_i <= n; i += vl_i) {
                const uint32_t *base = (const uint32_t *)(arr + i * stride);
                vuint32m1_t v = __riscv_vlse32_v_u32m1(base, byte_stride, vl);
                vuint32m1_t signbit = __riscv_vsrl_vx_u32m1(v, 31, vl);
                vuint32m1_t signmask = __riscv_vsub_vv_u32m1(vzero, signbit, vl);
                vuint32m1_t x = __riscv_vxor_vv_u32m1(v, signmask, vl);
                vuint32m1_t vabs = __riscv_vsub_vv_u32m1(x, signmask, vl);

                vuint32m1_t q = __riscv_vdivu_vx_u32m1(vabs, place, vl);
                vuint32m1_t digit = __riscv_vremu_vx_u32m1(q, 10u, vl);

                vuint32m1_t vnew = __riscv_vsub_vv_u32m1(v, digit, vl);
                __riscv_vsse32_v_u32m1((uint32_t *)(arr + i * stride), byte_stride, vnew, vl);

                vacc = __riscv_vadd_vv_u32m1(vacc, digit, vl);
            }

            for (; i < n; ++i) {
                int *p = arr + i * stride;
                int v = *p;
                unsigned int abs_v = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                int digit = (int)((abs_v / place) % 10u);
                *p = v - digit;
                pass_delta_tail += digit;
            }
        } else if (threshold >= 10) {
            for (; i + vl_i <= n; i += vl_i) {
                const uint32_t *base = (const uint32_t *)(arr + i * stride);
                vuint32m1_t v = __riscv_vlse32_v_u32m1(base, byte_stride, vl);
                vuint32m1_t signbit = __riscv_vsrl_vx_u32m1(v, 31, vl);
                vuint32m1_t signmask = __riscv_vsub_vv_u32m1(vzero, signbit, vl);
                vuint32m1_t x = __riscv_vxor_vv_u32m1(v, signmask, vl);
                vuint32m1_t vabs = __riscv_vsub_vv_u32m1(x, signmask, vl);

                vuint32m1_t q = __riscv_vdivu_vx_u32m1(vabs, place, vl);
                vuint32m1_t digit = __riscv_vremu_vx_u32m1(q, 10u, vl);

                vuint32m1_t vnew = __riscv_vadd_vx_u32m1(v, place, vl);
                __riscv_vsse32_v_u32m1((uint32_t *)(arr + i * stride), byte_stride, vnew, vl);

                vuint32m1_t neg_digit = __riscv_vsub_vv_u32m1(vzero, digit, vl);
                vacc = __riscv_vadd_vv_u32m1(vacc, neg_digit, vl);
            }

            for (; i < n; ++i) {
                int *p = arr + i * stride;
                int v = *p;
                unsigned int abs_v = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                int digit = (int)((abs_v / place) % 10u);
                *p = v + (int)place;
                pass_delta_tail -= digit;
            }
        } else {
            const uint32_t thr_u = (uint32_t)threshold;
            for (; i + vl_i <= n; i += vl_i) {
                const uint32_t *base = (const uint32_t *)(arr + i * stride);
                vuint32m1_t v = __riscv_vlse32_v_u32m1(base, byte_stride, vl);
                vuint32m1_t signbit = __riscv_vsrl_vx_u32m1(v, 31, vl);
                vuint32m1_t signmask = __riscv_vsub_vv_u32m1(vzero, signbit, vl);
                vuint32m1_t x = __riscv_vxor_vv_u32m1(v, signmask, vl);
                vuint32m1_t vabs = __riscv_vsub_vv_u32m1(x, signmask, vl);

                vuint32m1_t q = __riscv_vdivu_vx_u32m1(vabs, place, vl);
                vuint32m1_t digit = __riscv_vremu_vx_u32m1(q, 10u, vl);

                vbool32_t m = __riscv_vmsgeu_vx_u32m1_b32(digit, thr_u, vl);

                vuint32m1_t vnew = __riscv_vadd_vx_u32m1(v, place, vl);
                vuint32m1_t vadj = __riscv_vadd_vx_u32m1(digit, place, vl);
                vnew = __riscv_vsub_vv_u32m1_m(m, vnew, vadj, vl);
                __riscv_vsse32_v_u32m1((uint32_t *)(arr + i * stride), byte_stride, vnew, vl);

                vuint32m1_t vcontrib = __riscv_vsub_vv_u32m1(vzero, digit, vl);
                vuint32m1_t vtwodigit = __riscv_vadd_vv_u32m1(digit, digit, vl);
                vcontrib = __riscv_vadd_vv_u32m1_m(m, vcontrib, vtwodigit, vl);
                vacc = __riscv_vadd_vv_u32m1(vacc, vcontrib, vl);
            }

            for (; i < n; ++i) {
                int *p = arr + i * stride;
                int v = *p;
                unsigned int abs_v = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                int digit = (int)((abs_v / place) % 10u);

                if (digit >= threshold) {
                    *p = v - digit;
                    pass_delta_tail += digit;
                } else {
                    *p = v + (int)place;
                    pass_delta_tail -= digit;
                }
            }
        }

        vuint32m1_t vsum_init = __riscv_vmv_v_x_u32m1((uint32_t)pass_delta_tail, vl);
        vuint32m1_t vsum_red = __riscv_vredsum_vs_u32m1_u32m1(vacc, vsum_init, vl);
        uint32_t tmp_sum;
        __riscv_vse32_v_u32m1(&tmp_sum, vsum_red, (size_t)1);
        total += (int)(int32_t)tmp_sum;

        if (place > max_abs / 10u) {
            break;
        }
        place *= 10u;
    }

    return total;
}
