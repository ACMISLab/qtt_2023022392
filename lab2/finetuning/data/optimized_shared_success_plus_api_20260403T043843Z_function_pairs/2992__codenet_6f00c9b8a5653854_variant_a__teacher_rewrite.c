/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2992
 * Dataset record id: teacher::codenet_6f00c9b8a5653854_variant_a::grounded_direct_v1
 * sample_id: codenet_6f00c9b8a5653854_variant_a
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
int reduce_strided_peaks(int *arr, int n, int stride, int decay)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (decay < 0) {
        decay = -decay;
    }

    for (int active = n; active > 1; --active) {
        int peak_idx = 0;
        int peak_val = arr[0];

        for (int i = stride; i < active; i += stride) {
            int v = arr[i];
            if (v > peak_val) {
                peak_val = v;
                peak_idx = i;
            }
        }

        if (peak_idx != active - 1) {
            int peak = arr[peak_idx];
            for (int j = peak_idx; j < active - 1; ++j) {
                arr[j] = arr[j + 1];
            }
            arr[active - 1] = peak;
        }

        int *tail = arr + (active - 1);
        if (*tail > decay) {
            *tail -= decay;
        } else if (*tail < -decay) {
            *tail += decay;
        } else {
            *tail = 0;
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        if ((i % stride) == 0) {
            total += arr[i];
        } else {
            total -= arr[i] / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_peaks(int *arr, int n, int stride, int decay)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (decay < 0) {
        decay = -decay;
    }

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        for (int active = n; active > 1; --active) {
            int peak_idx = 0;
            int peak_val = arr[0];

            int count = (active - 1) / stride;
            for (int k = 1; k <= count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k + 1));
                vint32m1_t vs = (stride == 1)
                                    ? __riscv_vle32_v_i32m1(arr + k, vl)
                                    : __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)k * stride, byte_stride, vl);

                vint32m1_t vmin = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
                vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(vs, vmin, vl);
                int chunk_max = __riscv_vmv_x_s_i32m1_i32(vmax);
                if (chunk_max > peak_val) {
                    peak_val = chunk_max;
                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vs, chunk_max, vl);
                    long first = __riscv_vfirst_m_b32(meq, vl);
                    peak_idx = (k + (int)first) * stride;
                }
                k += (int)vl;
            }

            if (peak_idx != active - 1) {
                int peak = arr[peak_idx];
                int j = peak_idx;
                while (j < active - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((active - 1) - j));
                    vint32m1_t vnext = __riscv_vle32_v_i32m1(arr + j + 1, vl);
                    __riscv_vse32_v_i32m1(arr + j, vnext, vl);
                    j += (int)vl;
                }
                arr[active - 1] = peak;
            }

            int *tail = arr + (active - 1);
            int t = *tail;
            if (t > decay) {
                t -= decay;
            } else if (t < -decay) {
                t += decay;
            } else {
                t = 0;
            }
            *tail = t;
        }
    }

    int total;
    {
        size_t vlmax_n = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc_half = __riscv_vmv_v_x_i32m1(0, vlmax_n);
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(arr + i, vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            vint32m1_t bias = __riscv_vand_vx_i32m1(sign, 1, vl);
            vint32m1_t v_adj = __riscv_vadd_vv_i32m1(v, bias, vl);
            vint32m1_t v_half = __riscv_vsra_vx_i32m1(v_adj, 1, vl);
            vacc_half = __riscv_vadd_vv_i32m1(vacc_half, v_half, vl);
            i += (int)vl;
        }

        vint32m1_t vzero_n = __riscv_vmv_v_x_i32m1(0, vlmax_n);
        vint32m1_t vsum_half = __riscv_vredsum_vs_i32m1_i32m1(vacc_half, vzero_n, vlmax_n);
        int sum_all_half = __riscv_vmv_x_s_i32m1_i32(vsum_half);

        int count = (n - 1) / stride + 1;
        size_t vlmax_c = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc_mult = __riscv_vmv_v_x_i32m1(0, vlmax_c);
        vint32m1_t vacc_mult_half = __riscv_vmv_v_x_i32m1(0, vlmax_c);
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t v = (stride == 1)
                                ? __riscv_vle32_v_i32m1(arr + k, vl)
                                : __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)k * stride, byte_stride, vl);

            vacc_mult = __riscv_vadd_vv_i32m1(vacc_mult, v, vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            vint32m1_t bias = __riscv_vand_vx_i32m1(sign, 1, vl);
            vint32m1_t v_adj = __riscv_vadd_vv_i32m1(v, bias, vl);
            vint32m1_t v_half = __riscv_vsra_vx_i32m1(v_adj, 1, vl);
            vacc_mult_half = __riscv_vadd_vv_i32m1(vacc_mult_half, v_half, vl);
            k += (int)vl;
        }

        vint32m1_t vzero_c = __riscv_vmv_v_x_i32m1(0, vlmax_c);
        vint32m1_t vsum_mult = __riscv_vredsum_vs_i32m1_i32m1(vacc_mult, vzero_c, vlmax_c);
        vint32m1_t vsum_mult_half = __riscv_vredsum_vs_i32m1_i32m1(vacc_mult_half, vzero_c, vlmax_c);
        int sum_mult = __riscv_vmv_x_s_i32m1_i32(vsum_mult);
        int sum_mult_half = __riscv_vmv_x_s_i32m1_i32(vsum_mult_half);

        total = sum_mult - sum_all_half + sum_mult_half;
    }

    return total;
}
