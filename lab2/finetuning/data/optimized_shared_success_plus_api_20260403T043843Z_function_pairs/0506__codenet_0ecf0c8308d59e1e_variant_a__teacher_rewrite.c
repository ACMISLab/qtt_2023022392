/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0506
 * Dataset record id: teacher::codenet_0ecf0c8308d59e1e_variant_a::grounded_direct_v1
 * sample_id: codenet_0ecf0c8308d59e1e_variant_a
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
int strided_histogram_balance(const unsigned char *arr, int len, int stride, int pivot, int *mode_value, int *mode_count)
{
    int hist[256];
    int i;
    int gain = 0;
    int loss = 0;
    int best_val = 0;
    int best_cnt = 0;

    if (!arr || !mode_value || !mode_count || len <= 0) return -1;
    if (stride <= 0) stride = 1;
    if (pivot < 0) pivot = 0;
    if (pivot > 255) pivot = 255;

    for (i = 0; i < 256; ++i) hist[i] = 0;

    for (i = 0; i < len; i += stride) {
        unsigned char v = *(arr + i);
        int c = ++hist[v];

        if (c > best_cnt || (c == best_cnt && (int)v < best_val)) {
            best_cnt = c;
            best_val = (int)v;
        }

        if ((int)v >= pivot) {
            gain += (int)v - pivot;
        } else {
            loss += pivot - (int)v;
        }

        if (i >= stride) {
            int diff = (int)v - (int)*(arr + i - stride);
            if (diff < 0) diff = -diff;
            gain += diff / 2;
        }
    }

    *mode_value = best_val;
    *mode_count = best_cnt;
    return gain - loss;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_histogram_balance(const unsigned char *arr, int len, int stride, int pivot, int *mode_value, int *mode_count)
{
    int hist[256];
    int gain = 0;
    int loss = 0;

    if (!arr || !mode_value || !mode_count || len <= 0) return -1;
    if (stride <= 0) stride = 1;
    if (pivot < 0) pivot = 0;
    if (pivot > 255) pivot = 255;

    for (int i = 0; i < 256; ++i) {
        hist[i] = 0;
    }

    int count = 1 + (len - 1) / stride;

    {
        int processed = 0;
        unsigned int prev_val = 0;

        while (processed < count) {
            size_t vl = __riscv_vsetvl_e8mf4((size_t)(count - processed));
            const unsigned char *base = arr + (ptrdiff_t)processed * (ptrdiff_t)stride;
            vuint8mf4_t v8 = __riscv_vlse8_v_u8mf4(base, (ptrdiff_t)stride, vl);
            vuint32m1_t v = __riscv_vzext_vf4_u32m1(v8, vl);

            unsigned int first_val = __riscv_vmv_x_s_u32m1_u32(v);
            if (processed == 0) {
                prev_val = first_val;
            }

            vuint32m1_t vpivot = __riscv_vmv_v_x_u32m1((unsigned int)pivot, vl);

            vuint32m1_t vmax_p = __riscv_vmaxu_vx_u32m1(v, (unsigned int)pivot, vl);
            vuint32m1_t pos = __riscv_vsub_vv_u32m1(vmax_p, vpivot, vl);

            vuint32m1_t vmin_p = __riscv_vminu_vx_u32m1(v, (unsigned int)pivot, vl);
            vuint32m1_t neg = __riscv_vsub_vv_u32m1(vpivot, vmin_p, vl);

            vuint32m1_t rpos = __riscv_vredsum_vs_u32m1_u32m1(pos, __riscv_vmv_v_x_u32m1(0, vl), vl);
            vuint32m1_t rneg = __riscv_vredsum_vs_u32m1_u32m1(neg, __riscv_vmv_v_x_u32m1(0, vl), vl);
            gain += (int)__riscv_vmv_x_s_u32m1_u32(rpos);
            loss += (int)__riscv_vmv_x_s_u32m1_u32(rneg);

            vuint32m1_t vprev_fill = __riscv_vmv_v_x_u32m1(prev_val, vl);
            vuint32m1_t vprev = __riscv_vslideup_vx_u32m1(vprev_fill, v, 1, vl);

            vuint32m1_t vmax_d = __riscv_vmaxu_vv_u32m1(v, vprev, vl);
            vuint32m1_t vmin_d = __riscv_vminu_vv_u32m1(v, vprev, vl);
            vuint32m1_t diff = __riscv_vsub_vv_u32m1(vmax_d, vmin_d, vl);
            vuint32m1_t diff2 = __riscv_vsrl_vx_u32m1(diff, 1, vl);

            vuint32m1_t rdiff = __riscv_vredsum_vs_u32m1_u32m1(diff2, __riscv_vmv_v_x_u32m1(0, vl), vl);
            gain += (int)__riscv_vmv_x_s_u32m1_u32(rdiff);

            prev_val = __riscv_vmv_x_s_u32m1_u32(__riscv_vslidedown_vx_u32m1(v, vl - 1, vl));
            processed += (int)vl;
        }
    }

    for (int i = 0; i < len; i += stride) {
        unsigned char v = *(arr + i);
        ++hist[v];
    }

    int best_val = 0;
    int best_cnt = 0;
    for (int v = 0; v < 256; ++v) {
        int c = hist[v];
        if (c > best_cnt) {
            best_cnt = c;
            best_val = v;
        }
    }

    *mode_value = best_val;
    *mode_count = best_cnt;
    return gain - loss;
}
