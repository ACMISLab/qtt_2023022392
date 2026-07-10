/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1272
 * Dataset record id: teacher::codenet_2d645d6ba91e78aa_variant_a::grounded_direct_v1
 * sample_id: codenet_2d645d6ba91e78aa_variant_a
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
void scatter_max_excluding_self(const int *src, int n, int stride, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return;
    }

    int max1 = src[0];
    int max2 = 0;
    int count1 = 1;
    int has_second = 0;

    for (int i = 1; i < n; ++i) {
        int v = src[i * stride];
        if (v > max1) {
            max2 = max1;
            has_second = 1;
            max1 = v;
            count1 = 1;
        } else if (v == max1) {
            count1 += 1;
        } else if (!has_second || v > max2) {
            max2 = v;
            has_second = 1;
        }
    }

    if (!has_second) {
        max2 = max1;
    }

    for (int i = 0; i < n; ++i) {
        int v = src[i * stride];
        if (v == max1 && count1 == 1) {
            dst[i] = max2;
        } else {
            dst[i] = max1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void scatter_max_excluding_self(const int *src, int n, int stride, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return;
    }

    int max1 = src[0];
    int max2 = 0;
    int count1 = 1;
    int has_second = 0;

    for (int i = 1; i < n; ++i) {
        int v = src[i * stride];
        if (v > max1) {
            max2 = max1;
            has_second = 1;
            max1 = v;
            count1 = 1;
        } else if (v == max1) {
            count1 += 1;
        } else if (!has_second || v > max2) {
            max2 = v;
            has_second = 1;
        }
    }

    if (!has_second) {
        max2 = max1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int unique_max = (count1 == 1);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vs;
        if (stride == 1) {
            vs = __riscv_vle32_v_i32m1(src + i, vl);
        } else {
            vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        }
        vint32m1_t out = __riscv_vmv_v_x_i32m1(max1, vl);
        if (unique_max) {
            vbool32_t is_max = __riscv_vmseq_vx_i32m1_b32(vs, max1, vl);
            out = __riscv_vmerge_vxm_i32m1(out, max2, is_max, vl);
        }
        __riscv_vse32_v_i32m1(dst + i, out, vl);
        i += (int)vl;
    }
}
