/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3769
 * Dataset record id: teacher::codenet_90d588e3a2de2631_variant_a::grounded_direct_v1
 * sample_id: codenet_90d588e3a2de2631_variant_a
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
int update_alpha_histogram_strided(int *hist, const char *s, int begin, int length, int stride, int delta, int clip_abs) {
    if (!hist || !s || begin < 0 || length <= 0 || stride <= 0 || clip_abs < 0) {
        return 0;
    }

    const char *p = s + begin;
    int total_change = 0;

    for (int k = 0; k < length; ++k) {
        unsigned char c = (unsigned char)p[k * stride];
        int idx = -1;

        if (c >= (unsigned char)'a' && c <= (unsigned char)'z') {
            idx = (int)(c - (unsigned char)'a');
        } else if (c >= (unsigned char)'A' && c <= (unsigned char)'Z') {
            idx = (int)(c - (unsigned char)'A');
        }

        if (idx >= 0) {
            int old_value = hist[idx];
            int new_value = old_value + delta;

            if (new_value > clip_abs) {
                new_value = clip_abs;
            } else if (new_value < -clip_abs) {
                new_value = -clip_abs;
            }

            hist[idx] = new_value;
            total_change += (new_value >= old_value) ? (new_value - old_value) : (old_value - new_value);
        }
    }

    return total_change;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_alpha_histogram_strided(int *hist, const char *s, int begin, int length, int stride, int delta, int clip_abs)
{
    if (!hist || !s || begin < 0 || length <= 0 || stride <= 0 || clip_abs < 0) {
        return 0;
    }

    const uint8_t *base = (const uint8_t *)s + (ptrdiff_t)begin;
    ptrdiff_t byte_stride = (ptrdiff_t)stride;

    size_t vlmax = __riscv_vsetvl_e8mf4((size_t)length);
    vint32m1_t c0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c1 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c3 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c4 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c5 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c6 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c7 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c8 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c9 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c10 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c11 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c12 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c13 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c14 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c15 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c16 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c17 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c18 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c19 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c20 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c21 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c22 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c23 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c24 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t c25 = __riscv_vmv_v_x_i32m1(0, vlmax);

    int remaining = length;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8mf4((size_t)remaining);
        vuint8mf4_t vch = __riscv_vlse8_v_u8mf4(base, byte_stride, vl);
        vuint8mf4_t vcl = __riscv_vor_vx_u8mf4(vch, 0x20u, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        c0 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'a', vl), c0, vone, vl);
        c1 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'b', vl), c1, vone, vl);
        c2 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'c', vl), c2, vone, vl);
        c3 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'d', vl), c3, vone, vl);
        c4 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'e', vl), c4, vone, vl);
        c5 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'f', vl), c5, vone, vl);
        c6 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'g', vl), c6, vone, vl);
        c7 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'h', vl), c7, vone, vl);
        c8 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'i', vl), c8, vone, vl);
        c9 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'j', vl), c9, vone, vl);
        c10 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'k', vl), c10, vone, vl);
        c11 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'l', vl), c11, vone, vl);
        c12 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'m', vl), c12, vone, vl);
        c13 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'n', vl), c13, vone, vl);
        c14 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'o', vl), c14, vone, vl);
        c15 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'p', vl), c15, vone, vl);
        c16 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'q', vl), c16, vone, vl);
        c17 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'r', vl), c17, vone, vl);
        c18 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'s', vl), c18, vone, vl);
        c19 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'t', vl), c19, vone, vl);
        c20 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'u', vl), c20, vone, vl);
        c21 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'v', vl), c21, vone, vl);
        c22 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'w', vl), c22, vone, vl);
        c23 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'x', vl), c23, vone, vl);
        c24 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'y', vl), c24, vone, vl);
        c25 = __riscv_vadd_vv_i32m1_m(__riscv_vmseq_vx_u8mf4_b32(vcl, (uint8_t)'z', vl), c25, vone, vl);

        base += (ptrdiff_t)vl * byte_stride;
        remaining -= (int)vl;
    }

    int counts[26];
    int red_buf[1];
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);

    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c0, vzero, vlmax), 1);
    counts[0] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c1, vzero, vlmax), 1);
    counts[1] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c2, vzero, vlmax), 1);
    counts[2] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c3, vzero, vlmax), 1);
    counts[3] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c4, vzero, vlmax), 1);
    counts[4] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c5, vzero, vlmax), 1);
    counts[5] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c6, vzero, vlmax), 1);
    counts[6] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c7, vzero, vlmax), 1);
    counts[7] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c8, vzero, vlmax), 1);
    counts[8] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c9, vzero, vlmax), 1);
    counts[9] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c10, vzero, vlmax), 1);
    counts[10] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c11, vzero, vlmax), 1);
    counts[11] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c12, vzero, vlmax), 1);
    counts[12] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c13, vzero, vlmax), 1);
    counts[13] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c14, vzero, vlmax), 1);
    counts[14] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c15, vzero, vlmax), 1);
    counts[15] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c16, vzero, vlmax), 1);
    counts[16] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c17, vzero, vlmax), 1);
    counts[17] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c18, vzero, vlmax), 1);
    counts[18] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c19, vzero, vlmax), 1);
    counts[19] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c20, vzero, vlmax), 1);
    counts[20] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c21, vzero, vlmax), 1);
    counts[21] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c22, vzero, vlmax), 1);
    counts[22] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c23, vzero, vlmax), 1);
    counts[23] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c24, vzero, vlmax), 1);
    counts[24] = red_buf[0];
    __riscv_vse32_v_i32m1(red_buf, __riscv_vredsum_vs_i32m1_i32m1(c25, vzero, vlmax), 1);
    counts[25] = red_buf[0];

    int total_change = 0;
    int high = clip_abs;
    int low = -clip_abs;

    for (int idx = 0; idx < 26; ++idx) {
        int cnt = counts[idx];
        if (cnt == 0 || delta == 0) {
            continue;
        }

        int old_value = hist[idx];
        long long raw = (long long)old_value + (long long)cnt * (long long)delta;
        int new_value;

        if (raw > (long long)high) {
            new_value = high;
        } else if (raw < (long long)low) {
            new_value = low;
        } else {
            new_value = (int)raw;
        }

        hist[idx] = new_value;
        total_change += (new_value >= old_value) ? (new_value - old_value) : (old_value - new_value);
    }

    return total_change;
}
