/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6844
 * Dataset record id: teacher::codenet_63ce34a4d5ef231c_variant_a::grounded_direct_v1
 * sample_id: codenet_63ce34a4d5ef231c_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reduce_strided_overlap(const int *a, const int *b, int n, int stride, int tolerance) {
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = -tolerance;
    }

    int score = 0;
    for (int i = 0; i < n; i += stride) {
        int ai = a[i];
        int min_gap = tolerance + 1;

        for (int j = 0; j < n; ++j) {
            if (j == i) {
                continue;
            }
            int gap = ai - b[j];
            if (gap < 0) {
                gap = -gap;
            }
            if (gap < min_gap) {
                min_gap = gap;
                if (min_gap == 0) {
                    break;
                }
            }
        }

        if (min_gap <= tolerance) {
            score += (tolerance - min_gap + 1);
        } else {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_overlap(const int *a, const int *b, int n, int stride, int tolerance)
{
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = -tolerance;
    }

    int score = 0;
    for (int i = 0; i < n; i += stride) {
        int ai = a[i];
        int min_gap = tolerance + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1(min_gap, vlmax);

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + j), vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vb, ai, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
            vint32m1_t vgap = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vbool32_t mne = __riscv_vmsne_vx_u32m1_b32(vid, (uint32_t)i, vl);
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(min_gap, vl);
            vgap = __riscv_vmerge_vvm_i32m1(vfill, vgap, mne, vl);

            vmin = __riscv_vmin_vv_i32m1(vmin, vgap, vl);
            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(min_gap, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
        min_gap = __riscv_vmv_x_s_i32m1_i32(vred);

        if (min_gap <= tolerance) {
            score += (tolerance - min_gap + 1);
        } else {
            score -= 1;
        }
    }

    return score;
}
