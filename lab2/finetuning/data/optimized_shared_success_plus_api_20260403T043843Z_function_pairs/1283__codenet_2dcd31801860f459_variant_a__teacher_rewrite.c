/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1283
 * Dataset record id: teacher::codenet_2dcd31801860f459_variant_a::grounded_direct_v1
 * sample_id: codenet_2dcd31801860f459_variant_a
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
int stride_histogram_similarity(const unsigned char *signal, int nsignal, const unsigned char *pattern, int npattern, int stride) {
    int hist[256];
    int score = 0;
    int i;

    if (!signal || !pattern || nsignal <= 0 || npattern <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < 256; ++i) {
        hist[i] = 0;
    }

    for (i = 0; i < npattern; ++i) {
        unsigned char v = pattern[i];
        hist[v] += 1;
    }

    for (i = 0; i < nsignal; i += stride) {
        const unsigned char *p = signal + i;
        unsigned char v = *p;

        if (hist[v] > 0) {
            score += hist[v];
            hist[v] -= 1;
        } else {
            score -= 2;
        }

        if (i + stride < nsignal && v == signal[i + stride]) {
            score += 1;
        }
    }

    for (i = 0; i < 256; ++i) {
        if (hist[i] > 0) {
            score -= hist[i];
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_histogram_similarity(const unsigned char *signal, int nsignal, const unsigned char *pattern, int npattern, int stride)
{
    int hist[256];
    int score = 0;
    int i;

    if (!signal || !pattern || nsignal <= 0 || npattern <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < 256;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hist + i, vz, vl);
        i += (int)vl;
    }

    for (i = 0; i < npattern; ++i) {
        unsigned char v = pattern[i];
        hist[v] += 1;
    }

    int limit = nsignal - stride;
    for (i = 0; i < nsignal; i += stride) {
        unsigned char v = signal[i];
        int hv = hist[v];
        if (hv > 0) {
            score += hv;
            hist[v] = hv - 1;
        } else {
            score -= 2;
        }
        if (i < limit && v == signal[i + stride]) {
            score += 1;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32mf2(256);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
    int k = 0;
    size_t remaining = 256;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32mf2(remaining);
        vint32mf2_t vh = __riscv_vle32_v_i32mf2((const int32_t *)(hist + k), vl);
        vacc = __riscv_vwmacc_vx_i64m1(vacc, 1, vh, vl);
        k += (int)vl;
        remaining -= vl;
    }
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    int64_t sum_buf[1];
    __riscv_vse64_v_i64m1(sum_buf, vred, 1);
    score -= (int)sum_buf[0];

    return score;
}
