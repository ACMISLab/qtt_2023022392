/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2733
 * Dataset record id: teacher::codenet_64fff84ddbc6e14d_variant_a::grounded_direct_v1
 * sample_id: codenet_64fff84ddbc6e14d_variant_a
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
int accumulate_stride_rank_penalty(const char *order, const char *buffer, int length, int stride, int *drop_bins, int bins) {
    int rank[26];
    int i;

    for (i = 0; i < 26; ++i) {
        rank[i] = -1;
    }

    for (i = 0; i < 26; ++i) {
        unsigned char c = (unsigned char)order[i];
        if (c >= 'a' && c <= 'z') {
            rank[c - 'a'] = i;
        }
    }

    if (stride <= 0) {
        stride = 1;
    }

    int total_penalty = 0;
    int prev_rank = -1;

    for (i = 0; i < length; i += stride) {
        unsigned char c = (unsigned char)*(buffer + i);
        if (c < 'a' || c > 'z') {
            continue;
        }

        int cur_rank = rank[c - 'a'];
        if (cur_rank < 0) {
            continue;
        }

        if (prev_rank >= 0) {
            if (cur_rank < prev_rank) {
                int drop = prev_rank - cur_rank;
                total_penalty += drop;

                if (drop_bins != 0 && bins > 0) {
                    int idx = (drop < bins) ? drop : (bins - 1);
                    if (idx >= 0) {
                        drop_bins[idx] += 1;
                    }
                }
            } else if (cur_rank == prev_rank) {
                total_penalty += 1;
            }
        }

        prev_rank = cur_rank;
    }

    return total_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stride_rank_penalty(const char *order, const char *buffer, int length, int stride, int *drop_bins, int bins)
{
    int32_t rank[26];
    for (int i = 0; i < 26; ++i) {
        rank[i] = -1;
    }

    for (int i = 0; i < 26; ++i) {
        unsigned char c = (unsigned char)order[i];
        if (c >= 'a' && c <= 'z') {
            rank[c - 'a'] = (int32_t)i;
        }
    }

    if (stride <= 0) {
        stride = 1;
    }

    if (length <= 0) {
        return 0;
    }

    int count = (length + stride - 1) / stride;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vpen_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int prev_rank = -1;

    int use_bins = (drop_bins != 0 && bins > 0);
    int max_bin = use_bins ? (bins - 1) : -1;
    if (max_bin > 25) {
        max_bin = 25;
    }

    int bin_counts[26];
    if (use_bins) {
        for (int b = 0; b <= max_bin; ++b) {
            bin_counts[b] = 0;
        }
    }

    for (int pos = 0; pos < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
        const uint8_t *base = (const uint8_t *)(buffer + (size_t)pos * (size_t)stride);

        vuint8mf4_t vch8 = __riscv_vlse8_v_u8mf4(base, (ptrdiff_t)stride, vl);
        vuint32m1_t vch = __riscv_vzext_vf4_u32m1(vch8, vl);

        vuint32m1_t vidx = __riscv_vsub_vx_u32m1(vch, (uint32_t)'a', vl);
        vbool32_t m_valid = __riscv_vmsleu_vx_u32m1_b32(vidx, (uint32_t)('z' - 'a'), vl);

        vuint32m1_t vbyte = __riscv_vsll_vx_u32m1(vidx, 2, vl);
        vint32m1_t vrank = __riscv_vloxei32_v_i32m1_m(m_valid, (const int32_t *)rank, vbyte, vl);
        vrank = __riscv_vmerge_vxm_i32m1(vrank, -1, m_valid, vl);

        vbool32_t m_ok = __riscv_vmsgt_vx_i32m1_b32(vrank, -1, vl);
        size_t k = __riscv_vcpop_m_b32(m_ok, vl);
        vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(vrank, m_ok, vl);

        if (k) {
            vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcomp, prev_rank, k);

            vbool32_t m_drop = __riscv_vmslt_vv_i32m1_b32(vcomp, vprev, k);
            vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vcomp, vprev, k);

            vint32m1_t vdrop_val = __riscv_vsub_vv_i32m1(vprev, vcomp, k);
            vint32m1_t vdrop = __riscv_vmerge_vxm_i32m1(vdrop_val, 0, m_drop, k);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, k);
            vint32m1_t veq = __riscv_vmerge_vxm_i32m1(vone, 0, m_eq, k);

            vint32m1_t vpen = __riscv_vadd_vv_i32m1(vdrop, veq, k);
            vpen_acc = __riscv_vadd_vv_i32m1(vpen_acc, vpen, k);

            if (use_bins) {
                int clamp = bins - 1;
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdrop, clamp, k);
                vint32m1_t vbin = __riscv_vmerge_vxm_i32m1(vclamp, -1, m_drop, k);

                for (int b = 0; b <= max_bin; ++b) {
                    vbool32_t m_b = __riscv_vmseq_vx_i32m1_b32(vbin, b, k);
                    bin_counts[b] += (int)__riscv_vcpop_m_b32(m_b, k);
                }
            }

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vcomp, (size_t)(k - 1), k);
            prev_rank = (int)__riscv_vmv_x_s_i32m1_i32(vlast);
        }

        pos += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vpen_acc, vzero, vlmax);
    int total_penalty = (int)__riscv_vmv_x_s_i32m1_i32(vres);

    if (use_bins) {
        for (int b = 0; b <= max_bin; ++b) {
            drop_bins[b] += bin_counts[b];
        }
    }

    return total_penalty;
}
