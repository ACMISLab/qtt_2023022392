/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5300
 * Dataset record id: teacher::codenet_d2b8f1b436e248ea_variant_a::grounded_direct_v1
 * sample_id: codenet_d2b8f1b436e248ea_variant_a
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
int extract_topk_strided(const int *src, int n, int stride, int k, int *top_vals, int *top_idx) {
    if (n <= 0 || k <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int filled = 0;
    for (int i = 0; i < n; i += stride) {
        int v = src[i];

        if (filled == k && v <= top_vals[k - 1]) {
            continue;
        }

        int pos = (filled < k) ? filled : (k - 1);
        if (filled < k) {
            filled++;
        }

        while (pos > 0) {
            int prev_v = top_vals[pos - 1];
            int prev_i = top_idx[pos - 1];
            if (v < prev_v || (v == prev_v && i >= prev_i)) {
                break;
            }
            if (pos < k) {
                top_vals[pos] = prev_v;
                top_idx[pos] = prev_i;
            }
            pos--;
        }

        top_vals[pos] = v;
        top_idx[pos] = i;
    }

    return filled;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_topk_strided(const int *src, int n, int stride, int k, int *top_vals, int *top_idx)
{
    if (n <= 0 || k <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int count = ((n - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int filled = 0;
    const int prefill = (k < count) ? k : count;
    for (int logical = 0; logical < prefill; ++logical) {
        int i = logical * stride;
        int v = src[i];

        int pos = filled;
        ++filled;
        while (pos > 0) {
            int prev_v = top_vals[pos - 1];
            int prev_i = top_idx[pos - 1];
            if (v < prev_v || (v == prev_v && i >= prev_i)) {
                break;
            }
            top_vals[pos] = prev_v;
            top_idx[pos] = prev_i;
            --pos;
        }
        top_vals[pos] = v;
        top_idx[pos] = i;
    }

    if (filled < k) {
        return filled;
    }

    int logical = prefill;
    while (logical < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - logical));
        const int idx_base = logical * stride;

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)(src + idx_base), byte_stride, vl);
        const int threshold = top_vals[k - 1];
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vsrc, threshold, vl);

        if (__riscv_vfirst_m_b32(m_gt, vl) >= 0) {
            size_t n_cand = __riscv_vcpop_m_b32(m_gt, vl);
            if (n_cand) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
                vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)idx_base, vl);

                vint32m1_t vvals_packed = __riscv_vcompress_vm_i32m1(vsrc, m_gt, vl);
                vuint32m1_t vidx_packed = __riscv_vcompress_vm_u32m1(vidx, m_gt, vl);

                size_t vl_store = __riscv_vsetvl_e32m1(n_cand);
                int vals_buf[n_cand];
                uint32_t idx_buf[n_cand];
                __riscv_vse32_v_i32m1((int32_t *)vals_buf, vvals_packed, vl_store);
                __riscv_vse32_v_u32m1((uint32_t *)idx_buf, vidx_packed, vl_store);

                for (size_t t = 0; t < n_cand; ++t) {
                    int v = vals_buf[t];
                    int i = (int)idx_buf[t];
                    if (v <= top_vals[k - 1]) {
                        continue;
                    }

                    int pos = k - 1;
                    while (pos > 0) {
                        int prev_v = top_vals[pos - 1];
                        int prev_i = top_idx[pos - 1];
                        if (v < prev_v || (v == prev_v && i >= prev_i)) {
                            break;
                        }
                        top_vals[pos] = prev_v;
                        top_idx[pos] = prev_i;
                        --pos;
                    }
                    top_vals[pos] = v;
                    top_idx[pos] = i;
                }
            }
        }

        logical += (int)vl;
    }

    return filled;
}
