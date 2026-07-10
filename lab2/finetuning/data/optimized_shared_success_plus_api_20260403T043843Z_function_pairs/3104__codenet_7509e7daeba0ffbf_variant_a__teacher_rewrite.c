/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3104
 * Dataset record id: teacher::codenet_7509e7daeba0ffbf_variant_a::grounded_direct_v1
 * sample_id: codenet_7509e7daeba0ffbf_variant_a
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
int scan_stride_compact(const int *src, int n, int stride, int threshold, int *dst, int dst_cap, long long *sum_out) {
    if (sum_out != NULL) {
        *sum_out = 0;
    }
    if (src == NULL || n <= 0 || stride <= 0 || dst_cap < 0 || (dst == NULL && dst_cap > 0)) {
        return 0;
    }

    int i = 0;
    int kept = 0;
    while (i < n) {
        int v = *(src + i * stride);
        if (v > threshold) {
            kept++;
        }
        i++;
    }

    i = 0;
    int w = 0;
    int prev = 0;
    int has_prev = 0;
    long long acc = 0;

    while (i < n) {
        int v = *(src + i * stride);
        if (v > threshold) {
            int transformed = has_prev ? (v - prev) : (v - threshold);
            if (transformed < 0) {
                transformed = 0;
            }
            if (w < dst_cap) {
                dst[w] = transformed;
            }
            acc += (long long)transformed;
            prev = v;
            has_prev = 1;
            w++;
        }
        i++;
    }

    if (sum_out != NULL) {
        *sum_out = acc;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_stride_compact(const int *src, int n, int stride, int threshold, int *dst, int dst_cap, long long *sum_out)
{
    if (sum_out != NULL) {
        *sum_out = 0;
    }
    if (src == NULL || n <= 0 || stride <= 0 || dst_cap < 0 || (dst == NULL && dst_cap > 0)) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int w = 0;
    int prev = 0;
    int has_prev = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        vbool32_t mask_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)remaining, vlmax);

        const int *base = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1_m(mask_valid, base, byte_stride, vlmax);

        vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vlmax);
        vbool32_t mask_keep = __riscv_vmand_mm_b32(mask_valid, mask_gt, vlmax);
        size_t kept_block = __riscv_vcpop_m_b32(mask_keep, vlmax);

        if (kept_block != 0) {
            unsigned kept_u = (unsigned)kept_block;
            vbool32_t mask_kept_lanes = __riscv_vmsltu_vx_u32m1_b32(vid, kept_u, vlmax);

            vint32m1_t vkept = __riscv_vcompress_vm_i32m1(vv, mask_keep, vlmax);

            int prev_base = has_prev ? prev : threshold;
            vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vkept, prev_base, vlmax);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vkept, vprev, vlmax);
            vdiff = __riscv_vmax_vx_i32m1(vdiff, 0, vlmax);

            vint32m1_t vdiff_z = __riscv_vmerge_vxm_i32m1(vdiff, 0, mask_kept_lanes, vlmax);
            vint64m2_t vdiff_w = __riscv_vwadd_vx_i64m2(vdiff_z, 0, vlmax);
            vsum = __riscv_vadd_vv_i64m2(vsum, vdiff_w, vlmax);

            int remaining_cap = dst_cap - w;
            if (remaining_cap > 0) {
                int store_count = remaining_cap < (int)kept_block ? remaining_cap : (int)kept_block;
                if (store_count > 0) {
                    size_t vl_store = __riscv_vsetvl_e32m1((size_t)store_count);
                    __riscv_vse32_v_i32m1(dst + w, vdiff, vl_store);
                }
            }

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vkept, (size_t)(kept_u - 1U), vlmax);
            prev = __riscv_vmv_x_s_i32m1_i32(vlast);
            has_prev = 1;
        }

        w += (int)kept_block;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    if (sum_out != NULL) {
        *sum_out = acc;
    }
    return w;
}
