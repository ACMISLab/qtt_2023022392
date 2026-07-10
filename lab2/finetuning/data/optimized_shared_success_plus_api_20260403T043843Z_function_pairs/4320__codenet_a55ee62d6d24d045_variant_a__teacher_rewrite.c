/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4320
 * Dataset record id: teacher::codenet_a55ee62d6d24d045_variant_a::grounded_direct_v1
 * sample_id: codenet_a55ee62d6d24d045_variant_a
 * split: train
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
int reduce_stride_digit_buckets(const int *arr, int n, int stride, int threshold, int *buckets, int bucket_count) {
    if (!arr || !buckets || n <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    int i = 0;
    int score = 0;

    while (i < n) {
        int v = *(arr + i * stride);
        long long mag = (long long)v;
        if (mag < 0) {
            mag = -mag;
        }

        int digits = 1;
        while (mag >= 10) {
            mag /= 10;
            digits++;
        }

        int b = digits - 1;
        if (b >= bucket_count) {
            b = bucket_count - 1;
        }

        if (v >= threshold) {
            buckets[b] += v;
            score += v - digits;
        } else {
            buckets[b] -= digits;
            score -= (threshold - v);
        }

        i++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_digit_buckets(const int *arr, int n, int stride, int threshold, int *buckets, int bucket_count)
{
    if (!arr || !buckets || n <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb1 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb3 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb4 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb5 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb6 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb7 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb8 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb9 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vb10 = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    const int32_t *base = (const int32_t *)arr;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vx, 31, vl);
        vint32m1_t vx_xor = __riscv_vxor_vv_i32m1(vx, vsign, vl);
        vint32m1_t vabsi = __riscv_vsub_vv_i32m1(vx_xor, vsign, vl);
        vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(vabsi);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, threshold, vl);

        vint32m1_t vcontrib_score = __riscv_vsub_vx_i32m1(vx, threshold, vl);
        vint32m1_t vth = __riscv_vmv_v_x_i32m1(threshold, vl);
        vint32m1_t vadj = __riscv_vsub_vv_i32m1(vth, vdigits, vl);
        vcontrib_score = __riscv_vadd_vv_i32m1_m(m_ge, vcontrib_score, vadj, vl);
        vscore = __riscv_vadd_vv_i32m1(vscore, vcontrib_score, vl);

        vint32m1_t vnegdig = __riscv_vneg_v_i32m1(vdigits, vl);
        vint32m1_t vbcontrib = __riscv_vmerge_vvm_i32m1(vnegdig, vx, m_ge, vl);

        vb1 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 1, vl), vb1, vbcontrib, vl);
        vb2 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 2, vl), vb2, vbcontrib, vl);
        vb3 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 3, vl), vb3, vbcontrib, vl);
        vb4 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 4, vl), vb4, vbcontrib, vl);
        vb5 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 5, vl), vb5, vbcontrib, vl);
        vb6 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 6, vl), vb6, vbcontrib, vl);
        vb7 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 7, vl), vb7, vbcontrib, vl);
        vb8 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 8, vl), vb8, vbcontrib, vl);
        vb9 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 9, vl), vb9, vbcontrib, vl);
        vb10 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdigits, 10, vl), vb10, vbcontrib, vl);

        i += (int)vl;
        base += (ptrdiff_t)stride * (ptrdiff_t)vl;
    }

    const int last = bucket_count - 1;
    int sum;

    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb1, vzero, vlmax));
    buckets[(0 <= last) ? 0 : 0] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb2, vzero, vlmax));
    buckets[(1 <= last) ? 1 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb3, vzero, vlmax));
    buckets[(2 <= last) ? 2 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb4, vzero, vlmax));
    buckets[(3 <= last) ? 3 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb5, vzero, vlmax));
    buckets[(4 <= last) ? 4 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb6, vzero, vlmax));
    buckets[(5 <= last) ? 5 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb7, vzero, vlmax));
    buckets[(6 <= last) ? 6 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb8, vzero, vlmax));
    buckets[(7 <= last) ? 7 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb9, vzero, vlmax));
    buckets[(8 <= last) ? 8 : last] += sum;
    sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vb10, vzero, vlmax));
    buckets[(9 <= last) ? 9 : last] += sum;

    int score = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vscore, vzero, vlmax));
    return score;
}
