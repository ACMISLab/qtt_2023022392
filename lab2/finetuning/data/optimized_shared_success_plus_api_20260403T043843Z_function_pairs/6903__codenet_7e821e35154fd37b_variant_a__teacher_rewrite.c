/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6903
 * Dataset record id: teacher::codenet_7e821e35154fd37b_variant_a::grounded_direct_v1
 * sample_id: codenet_7e821e35154fd37b_variant_a
 * split: val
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
int build_strided_delta_series(const int *src, int n, int stride, int lag, int clamp_step, int *dst, int dst_cap, long long *sum_out)
{
    if (sum_out) {
        *sum_out = 0;
    }
    if (!src || !dst || !sum_out || n <= 0 || stride <= 0 || lag <= 0 || dst_cap <= 0) {
        return 0;
    }
    if (clamp_step <= 0) {
        clamp_step = 1;
    }

    int sample_idx = 0;
    int out_idx = 0;
    long long acc = 0;

    while (sample_idx < n && out_idx < dst_cap) {
        int current = src[sample_idx];
        long long ref_idx_ll = (long long)sample_idx - (long long)lag * (long long)stride;

        if (ref_idx_ll >= 0) {
            int ref = src[(int)ref_idx_ll];
            int delta = current - ref;
            current = delta >= 0 ? delta : -delta;
        } else if (current < 0) {
            current = -current;
        }

        if (out_idx > 0) {
            int prev = dst[out_idx - 1];
            if (current > prev + clamp_step) {
                current = prev + clamp_step;
            } else if (current < prev - clamp_step) {
                current = prev - clamp_step;
            }
        }

        if ((current & 1) != 0 && out_idx > 0) {
            dst[out_idx - 1] -= 1;
            acc -= 1;
        }

        dst[out_idx] = current;
        acc += current;

        out_idx++;
        sample_idx += stride;
    }

    int k = 1;
    while (k < out_idx) {
        if (dst[k] < dst[k - 1]) {
            int lift = (dst[k - 1] - dst[k]) / 2;
            dst[k] += lift;
            acc += lift;
        }
        k++;
    }

    *sum_out = acc;
    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_delta_series(const int *src, int n, int stride, int lag, int clamp_step, int *dst, int dst_cap, long long *sum_out)
{
    if (sum_out) {
        *sum_out = 0;
    }
    if (!src || !dst || !sum_out || n <= 0 || stride <= 0 || lag <= 0 || dst_cap <= 0) {
        return 0;
    }
    if (clamp_step <= 0) {
        clamp_step = 1;
    }

    int sample_idx = 0;
    int out_idx = 0;

    while (sample_idx < n && out_idx < dst_cap) {
        int current = src[sample_idx];
        long long ref_idx_ll = (long long)sample_idx - (long long)lag * (long long)stride;

        if (ref_idx_ll >= 0) {
            int ref = src[(int)ref_idx_ll];
            int delta = current - ref;
            current = (delta >= 0) ? delta : -delta;
        } else if (current < 0) {
            current = -current;
        }

        if (out_idx > 0) {
            int prev = dst[out_idx - 1];
            if (current > prev + clamp_step) {
                current = prev + clamp_step;
            } else if (current < prev - clamp_step) {
                current = prev - clamp_step;
            }
        }

        if ((current & 1) != 0 && out_idx > 0) {
            dst[out_idx - 1] -= 1;
        }

        dst[out_idx] = current;
        out_idx++;
        sample_idx += stride;
    }

    int k = 1;
    while (k < out_idx) {
        if (dst[k] < dst[k - 1]) {
            int lift = (dst[k - 1] - dst[k]) / 2;
            dst[k] += lift;
    }
    k++;
  }

    long long acc = 0;
    if (out_idx > 0) {
        size_t vlmax = __riscv_vsetvl_e64m4((size_t)out_idx);
        vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vlmax);

        for (int i = 0; i < out_idx;) {
            size_t vl32 = __riscv_vsetvl_e32m2((size_t)(out_idx - i));
            vint32m2_t v32 = __riscv_vle32_v_i32m2((const int32_t *)(dst + i), vl32);
            vint64m4_t v64 = __riscv_vwadd_vx_i64m4(v32, 0, vl32);
            vacc = __riscv_vadd_vv_i64m4(vacc, v64, vl32);
            i += (int)vl32;
        }

        __riscv_vsetvl_e64m4(vlmax);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m4_i64m1(vacc, z, vlmax);
        acc = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    *sum_out = acc;
    return out_idx;
}
