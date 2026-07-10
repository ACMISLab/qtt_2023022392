/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0345
 * Dataset record id: teacher::codenet_043c989e06da8cc8_variant_b::grounded_direct_v1
 * sample_id: codenet_043c989e06da8cc8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void median_filter3x3_scalar(const float *src, float *dst, int rows, int cols, int stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int p = 0;
    int total = rows * stride;
    while (p < total) {
        dst[p] = src[p];
        p++;
    }

    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            float window[9];
            int k = 0;

            int dr = -1;
            while (dr <= 1) {
                int dc = -1;
                while (dc <= 1) {
                    window[k] = src[(r + dr) * stride + (c + dc)];
                    k++;
                    dc++;
                }
                dr++;
            }

            int i = 1;
            while (i < 9) {
                float temp = window[i];
                int j = i - 1;
                while (j >= 0 && temp < window[j]) {
                    window[j + 1] = window[j];
                    j--;
                }
                window[j + 1] = temp;
                i++;
            }

            dst[r * stride + c] = window[4];
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void median_filter3x3_scalar(const float *src, float *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int p = 0;
    int total = rows * stride;
    while (p < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
        vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + p, vl);
        __riscv_vse32_v_f32m1(dst + p, vsrc, vl);
        p += (int)vl;
    }

    int r = 1;
    while (r < rows - 1) {
        int c = 1;

#define VSWAP_F32(a, b)                                                       \
    do {                                                                      \
        vbool32_t _m = __riscv_vmflt_vv_f32m1_b32((b), (a), vl);              \
        vfloat32m1_t _ta = __riscv_vmerge_vvm_f32m1((a), (b), _m, vl);        \
        vfloat32m1_t _tb = __riscv_vmerge_vvm_f32m1((b), (a), _m, vl);        \
        (a) = _ta;                                                            \
        (b) = _tb;                                                            \
    } while (0)

#define VSORT3_F32(a, b, c)                                                   \
    do {                                                                      \
        VSWAP_F32((a), (b));                                                  \
        VSWAP_F32((b), (c));                                                  \
        VSWAP_F32((a), (b));                                                  \
    } while (0)

        int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

            const float *row0 = src + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride + c;
            const float *row1 = src + (ptrdiff_t)r * (ptrdiff_t)stride + c;
            const float *row2 = src + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride + c;

            vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row0 - 1, vl);
            vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row0, vl);
            vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row0 + 1, vl);
            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row1 - 1, vl);
            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row1, vl);
            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row1 + 1, vl);
            vfloat32m1_t c0 = __riscv_vle32_v_f32m1(row2 - 1, vl);
            vfloat32m1_t c1 = __riscv_vle32_v_f32m1(row2, vl);
            vfloat32m1_t c2 = __riscv_vle32_v_f32m1(row2 + 1, vl);

            VSORT3_F32(a0, a1, a2);
            VSORT3_F32(b0, b1, b2);
            VSORT3_F32(c0, c1, c2);

            vfloat32m1_t t0 = a0;
            vfloat32m1_t t1 = b0;
            vfloat32m1_t t2 = c0;
            VSORT3_F32(t0, t1, t2);
            vfloat32m1_t max_of_mins = t2;

            t0 = a1;
            t1 = b1;
            t2 = c1;
            VSORT3_F32(t0, t1, t2);
            vfloat32m1_t med_of_mids = t1;

            t0 = a2;
            t1 = b2;
            t2 = c2;
            VSORT3_F32(t0, t1, t2);
            vfloat32m1_t min_of_maxs = t0;

            t0 = max_of_mins;
            t1 = med_of_mids;
            t2 = min_of_maxs;
            VSORT3_F32(t0, t1, t2);

            float *outp = dst + (ptrdiff_t)r * (ptrdiff_t)stride + c;
            __riscv_vse32_v_f32m1(outp, t1, vl);

            c += (int)vl;
        }
        r++;
    }
}
