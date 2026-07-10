/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2289
 * Dataset record id: teacher::codenet_52cc0a2f20f3121e_variant_a::grounded_direct_v1
 * sample_id: codenet_52cc0a2f20f3121e_variant_a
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
long long stable_stride_rank_scatter(const int *src, int *dst, unsigned char *used, int n, int stride, int clip_max)
{
    if (!src || !dst || !used || n <= 0 || stride <= 0) {
        return 0;
    }

    int p = 0;
    while (p < n) {
        used[p] = 0;
        dst[p] = 0;
        p++;
    }

    long long displacement = 0;
    int i = 0;
    while (i < n) {
        int value = src[i];
        if (value > clip_max) {
            value = clip_max;
        }

        int base = i % stride;
        int rank = 0;
        int j = base;

        while (j < n) {
            int other = src[j];
            if (other > clip_max) {
                other = clip_max;
            }
            if (other < value || (other == value && j < i)) {
                rank++;
            }
            j += stride;
        }

        int pos = base + rank * stride;
        while (pos < n && used[pos]) {
            pos += stride;
        }

        if (pos < n) {
            dst[pos] = value;
            used[pos] = 1;
            if (pos >= i) {
                displacement += (long long)(pos - i);
            } else {
                displacement += (long long)(i - pos);
            }
        }

        i++;
    }

    long long checksum = 0;
    int k = 0;
    while (k < n) {
        if (!used[k]) {
            dst[k] = 0;
        }
        checksum += (long long)dst[k];
        k++;
    }

    return checksum + displacement;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stable_stride_rank_scatter(const int *src, int *dst, unsigned char *used, int n, int stride, int clip_max)
{
    if (!src || !dst || !used || n <= 0 || stride <= 0) {
        return 0;
    }

    int p = 0;
    while (p < n) {
        used[p] = 0;
        dst[p] = 0;
        p++;
    }

    long long displacement = 0;
    const long byte_stride = (long)stride * (long)sizeof(int);

    int i = 0;
    while (i < n) {
        int value = src[i];
        if (value > clip_max) {
            value = clip_max;
        }

        int base = i % stride;
        int j = base;

        size_t group_count = (size_t)((n - base + stride - 1) / stride);
        size_t vlmax = __riscv_vsetvl_e32m1(group_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (j < n) {
            int remain = (n - j + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

            vint32m1_t vother = __riscv_vlse32_v_i32m1(src + j, byte_stride, vl);
            vbool32_t m_clip = __riscv_vmsgt_vx_i32m1_b32(vother, clip_max, vl);
            vother = __riscv_vmerge_vxm_i32m1(vother, clip_max, m_clip, vl);

            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vother, value, vl);
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vother, value, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vlt = __riscv_vmerge_vxm_i32m1(vzero, 1, m_lt, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
            vuint32m1_t vj = __riscv_vmv_v_x_u32m1((uint32_t)j, vl);
            vuint32m1_t vidx = __riscv_vadd_vv_u32m1(vj, voff, vl);
            vbool32_t m_idx_lt = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)i, vl);

            vint32m1_t veq = __riscv_vmerge_vxm_i32m1(vzero, 1, m_eq, vl);
            vint32m1_t vidxlt = __riscv_vmerge_vxm_i32m1(vzero, 1, m_idx_lt, vl);
            vint32m1_t veq_idx = __riscv_vand_vv_i32m1(veq, vidxlt, vl);
            vint32m1_t vcond = __riscv_vor_vv_i32m1(vlt, veq_idx, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vcond, vl);

            j += (int)vl * stride;
        }

        vlmax = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(
            vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int rank = __riscv_vmv_x_s_i32m1_i32(vsum);

        int pos = base + rank * stride;
        while (pos < n && used[pos]) {
            pos += stride;
        }

        if (pos < n) {
            dst[pos] = value;
            used[pos] = 1;
            if (pos >= i) {
                displacement += (long long)(pos - i);
            } else {
                displacement += (long long)(i - pos);
            }
        }

        i++;
    }

    long long checksum = 0;
    int k = 0;
    while (k < n) {
        if (!used[k]) {
            dst[k] = 0;
        }
        checksum += (long long)dst[k];
        k++;
    }

    return checksum + displacement;
}
