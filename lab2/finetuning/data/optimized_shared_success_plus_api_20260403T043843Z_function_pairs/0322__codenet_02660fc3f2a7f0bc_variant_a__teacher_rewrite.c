/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0322
 * Dataset record id: teacher::codenet_02660fc3f2a7f0bc_variant_a::grounded_direct_v1
 * sample_id: codenet_02660fc3f2a7f0bc_variant_a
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
int stride_filter_compact(const int *in, int len, int start, int step, int threshold, int bias, int *out, int out_cap, long long *sum_out)
{
    if (in == 0 || out == 0 || sum_out == 0 || len <= 0 || out_cap <= 0 || step == 0) {
        return 0;
    }

    int i = start;
    int o = 0;
    long long acc = 0;
    int prev = 0;
    int has_prev = 0;

    while (i >= 0 && i < len && o < out_cap) {
        int v = *(in + i);
        if (v >= threshold) {
            int adjusted = v + bias;
            if (has_prev && adjusted < prev) {
                adjusted = prev - (prev - adjusted) / 2;
            }
            out[o++] = adjusted;
            prev = adjusted;
            has_prev = 1;
            acc += adjusted;
        } else {
            acc += v;
        }
        i += step;
    }

    i = 1;
    while (i < o) {
        out[i] = out[i] - out[i - 1];
        i++;
    }

    *sum_out = acc;
    return o;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_compact(const int *in, int len, int start, int step, int threshold, int bias, int *out, int out_cap, long long *sum_out)
{
    if (in == 0 || out == 0 || sum_out == 0 || len <= 0 || out_cap <= 0 || step == 0) {
        return 0;
    }

    int i = start;
    int o = 0;
    long long acc = 0;
    int prev = 0;
    int has_prev = 0;

    if (step == 1) {
        const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        while (i >= 0 && i < len && o < out_cap) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t vv = __riscv_vle32_v_i32m1(in + i, vl);
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vv, threshold, vl);

            unsigned long cnt = __riscv_vcpop_m_b32(m_ge, vl);
            if (cnt == 0) {
                vint64m1_t vs = __riscv_vwredsum_vs_i32m1_i64m1(vv, vzero, vl);
                acc += (long long)__riscv_vmv_x_s_i64m1_i64(vs);
                i += (int)vl;
                continue;
            }

            long first = __riscv_vfirst_m_b32(m_ge, vl);
            if (first > 0) {
                size_t vl2 = __riscv_vsetvl_e32m1((size_t)first);
                vint32m1_t vp = __riscv_vle32_v_i32m1(in + i, vl2);
                vint64m1_t vs = __riscv_vwredsum_vs_i32m1_i64m1(vp, vzero, vl2);
                acc += (long long)__riscv_vmv_x_s_i64m1_i64(vs);
                i += (int)first;
                continue;
            }

            int v = in[i];
            int adjusted = v + bias;
            if (has_prev && adjusted < prev) {
                adjusted = prev - (prev - adjusted) / 2;
            }
            out[o++] = adjusted;
            prev = adjusted;
            has_prev = 1;
            acc += (long long)adjusted;
            i += 1;
        }
    } else {
        while (i >= 0 && i < len && o < out_cap) {
            int v = *(in + i);
            if (v >= threshold) {
                int adjusted = v + bias;
                if (has_prev && adjusted < prev) {
                    adjusted = prev - (prev - adjusted) / 2;
                }
                out[o++] = adjusted;
                prev = adjusted;
                has_prev = 1;
                acc += (long long)adjusted;
            } else {
                acc += (long long)v;
            }
            i += step;
        }
    }

    i = 1;
    while (i < o) {
        out[i] = out[i] - out[i - 1];
        i++;
    }

    *sum_out = acc;

    return o;
}
