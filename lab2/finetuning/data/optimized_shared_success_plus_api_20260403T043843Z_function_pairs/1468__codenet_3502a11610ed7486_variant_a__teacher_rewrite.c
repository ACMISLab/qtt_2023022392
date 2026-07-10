/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1468
 * Dataset record id: teacher::codenet_3502a11610ed7486_variant_a::grounded_direct_v1
 * sample_id: codenet_3502a11610ed7486_variant_a
 * split: train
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
int build_stride_filtered_prefix(const int *values, int n, int stride, int min_keep, int *mask, int *prefix) {
    if (values == 0 || mask == 0 || prefix == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = (values[i] >= min_keep) ? 1 : 0;
    }

    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i]) {
            int pivot = values[i];
            for (int j = i + stride; j < n; j += stride) {
                int *mark = mask + j;
                const int *cur = values + j;
                if (*mark && *cur <= pivot) {
                    *mark = 0;
                } else if (*mark && (*cur - values[j - stride]) < 2) {
                    *mark = 0;
                }
            }
            kept++;
        }
        prefix[i] = kept;
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_filtered_prefix(const int *values, int n, int stride, int min_keep, int *mask, int *prefix)
{
    if (values == 0 || mask == 0 || prefix == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (min_keep == (-2147483647 - 1)) {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(mask + i), ones, vl);
            i += (int)vl;
        }
    } else {
        int32_t thresh = (int32_t)min_keep - 1;
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
            vbool32_t ge_mask = __riscv_vmsgt_vx_i32m1_b32(vs, thresh, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t out = __riscv_vmerge_vxm_i32m1(zeros, 1, ge_mask, vl);
            __riscv_vse32_v_i32m1((int32_t *)(mask + i), out, vl);
            i += (int)vl;
        }
    }

    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i]) {
            int32_t pivot = (int32_t)values[i];
            int start = i + stride;
            if (start < n) {
                int count = (n - start + stride - 1) / stride;
                int t = 0;
                while (t < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));

                    const int32_t *cur_ptr = (const int32_t *)(values + start + t * stride);
                    const int32_t *prev_ptr = (const int32_t *)(values + i + t * stride);
                    const int32_t *m_ptr = (const int32_t *)(mask + start + t * stride);

                    vint32m1_t vcur = __riscv_vlse32_v_i32m1(cur_ptr, byte_stride, vl);
                    vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_ptr, byte_stride, vl);
                    vint32m1_t vm = __riscv_vlse32_v_i32m1(m_ptr, byte_stride, vl);

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                    vbool32_t gt_mask = __riscv_vmsgt_vx_i32m1_b32(vcur, pivot, vl);
                    vint32m1_t gt_int = __riscv_vmerge_vxm_i32m1(vzero, 1, gt_mask, vl);
                    vint32m1_t cond1 = __riscv_vxor_vx_i32m1(gt_int, 1, vl);

                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
                    vbool32_t diff_gt1_mask = __riscv_vmsgt_vx_i32m1_b32(vdiff, 1, vl);
                    vint32m1_t diff_gt1_int = __riscv_vmerge_vxm_i32m1(vzero, 1, diff_gt1_mask, vl);
                    vint32m1_t cond2 = __riscv_vxor_vx_i32m1(diff_gt1_int, 1, vl);

                    vint32m1_t clear = __riscv_vor_vv_i32m1(cond1, cond2, vl);
                    vint32m1_t keepv = __riscv_vxor_vx_i32m1(clear, 1, vl);
                    vint32m1_t vout = __riscv_vand_vv_i32m1(vm, keepv, vl);

                    __riscv_vsse32_v_i32m1((int32_t *)(mask + start + t * stride), byte_stride, vout, vl);

                    t += (int)vl;
                }
            }
            kept++;
        }
        prefix[i] = kept;
    }

    return kept;
}
