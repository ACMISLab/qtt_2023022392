/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3724
 * Dataset record id: teacher::codenet_8f1c0bce6e62c1d1_variant_a::grounded_direct_v1
 * sample_id: codenet_8f1c0bce6e62c1d1_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int build_strided_prefix_profile(const unsigned char *arr, int length, int stride, unsigned char pivot, int *prefix_out) {
    int hist[256];
    int i;
    int heavy_delta = 0;
    int weighted_sum = 0;
    int running = 0;

    if (arr == 0 || prefix_out == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < 256; ++i) {
        hist[i] = 0;
    }

    for (i = 0; i < length; ++i) {
        unsigned char v = *(arr + i * stride);
        hist[v] += 1;

        if (v > pivot) {
            hist[pivot] += 1;
            heavy_delta += (int)v - (int)pivot;
        } else if ((i & 1) == 0 && v < 255) {
            hist[v + 1] += 1;
        }
    }

    for (i = 0; i < 256; ++i) {
        running += hist[i];
        prefix_out[i] = running;

        if (hist[i] > 0 && (i % 4 == 0)) {
            weighted_sum += hist[i] * i;
        }
    }

    return weighted_sum + heavy_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prefix_profile(const unsigned char *arr, int length, int stride, unsigned char pivot, int *prefix_out)
{
    int hist[256];
    int i;
    int heavy_delta = 0;
    int weighted_sum = 0;
    int running = 0;

    if (arr == 0 || prefix_out == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < 256; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hist + i, zeros, vl);
        i += (int)vl;
    }

    for (i = 0; i < length; ++i) {
        unsigned char v = *(arr + i * stride);
        hist[v] += 1;

        if (v > pivot) {
            hist[pivot] += 1;
            heavy_delta += (int)v - (int)pivot;
        } else if (((i & 1) == 0) && v < 255) {
            hist[(int)v + 1] += 1;
        }
    }

    for (i = 0; i < 256; ++i) {
        running += hist[i];
        prefix_out[i] = running;
    }

    {
        int idx = 0;
        size_t vl_acc = __riscv_vsetvl_e32m1(64);
        vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, vl_acc);

        while (idx < 64) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - idx));
            const uint32_t *hbase = (const uint32_t *)(hist + (idx << 2));
            vuint32m1_t vh = __riscv_vlse32_v_u32m1(hbase, 16, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vi = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 4, vl), (uint32_t)(idx << 2), vl);
            vuint32m1_t prod = __riscv_vmul_vv_u32m1(vh, vi, vl);
            vsum = __riscv_vadd_vv_u32m1(vsum, prod, vl);
            idx += (int)vl;
        }

        size_t vlr = __riscv_vsetvl_e32m1(64);
        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlr);
        vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vsum, vzero, vlr);
        uint32_t lane0 = 0;
        __riscv_vse32_v_u32m1(&lane0, vred, 1);
        weighted_sum = (int)lane0;
    }

    return weighted_sum + heavy_delta;
}
