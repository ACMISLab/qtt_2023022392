/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1495
 * Dataset record id: teacher::codenet_358b1bf7e1155bcb_variant_a::grounded_direct_v1
 * sample_id: codenet_358b1bf7e1155bcb_variant_a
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
int count_stride_histogram_matches_64(const int *data, int data_len,
                                      const int *pattern, int pattern_len,
                                      int stride) {
    if (data == 0 || pattern == 0 || data_len <= 0 || pattern_len <= 0 || stride <= 0) {
        return 0;
    }

    if ((long long)(pattern_len - 1) * (long long)stride >= (long long)data_len) {
        return 0;
    }

    int delta[64];
    for (int i = 0; i < 64; ++i) {
        delta[i] = 0;
    }

    int nonzero_bins = 0;
    for (int i = 0; i < pattern_len; ++i) {
        long long data_idx = (long long)i * (long long)stride;
        int p = pattern[i];
        int d = data[data_idx];

        if ((unsigned)p >= 64u || (unsigned)d >= 64u) {
            return 0;
        }

        int before = delta[p];
        delta[p] = before + 1;
        if (before == 0) {
            ++nonzero_bins;
        } else if (before == -1) {
            --nonzero_bins;
        }

        before = delta[d];
        delta[d] = before - 1;
        if (before == 0) {
            ++nonzero_bins;
        } else if (before == 1) {
            --nonzero_bins;
        }
    }

    int matches = (nonzero_bins == 0) ? 1 : 0;
    long long shift = (long long)pattern_len * (long long)stride;

    for (int start = 0; (long long)start + shift < (long long)data_len; start += stride) {
        int left = data[start];
        int right = data[(long long)start + shift];

        if ((unsigned)left >= 64u || (unsigned)right >= 64u) {
            return matches;
        }

        int before = delta[left];
        delta[left] = before + 1;
        if (before == 0) {
            ++nonzero_bins;
        } else if (before == -1) {
            --nonzero_bins;
        }

        before = delta[right];
        delta[right] = before - 1;
        if (before == 0) {
            ++nonzero_bins;
        } else if (before == 1) {
            --nonzero_bins;
        }

        if (nonzero_bins == 0) {
            ++matches;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_histogram_matches_64(const int *data, int data_len, const int *pattern, int pattern_len, int stride)
{
    if (data == 0 || pattern == 0 || data_len <= 0 || pattern_len <= 0 || stride <= 0) {
        return 0;
    }

    if ((long long)(pattern_len - 1) * (long long)stride >= (long long)data_len) {
        return 0;
    }

    int delta[64];
    for (int i = 0; i < 64; ++i) {
        delta[i] = 0;
    }

    size_t seg_vl = __riscv_vsetvl_e32m1(64);
    int seg = (int)seg_vl;

    int nonzero_bins = 0;
    for (int i = 0; i < pattern_len; ++i) {
        long long data_idx = (long long)i * (long long)stride;
        int p = pattern[i];
        int d = data[data_idx];

        if ((unsigned)p >= 64u || (unsigned)d >= 64u) {
            return 0;
        }

        if (p != d) {
            int before = delta[p];
            if (before == 0) {
                ++nonzero_bins;
            } else if (before == -1) {
                --nonzero_bins;
            }

            before = delta[d];
            if (before == 0) {
                ++nonzero_bins;
            } else if (before == 1) {
                --nonzero_bins;
            }

            int seg_p = (p / seg) * seg;
            int seg_d = (d / seg) * seg;
            if (seg_p == seg_d) {
                int start = seg_p;
                size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - start));
                vint32m1_t vdelta = __riscv_vle32_v_i32m1((const int32_t *)(delta + start), vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)start, vl);
                vbool32_t mp = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)p, vl);
                vbool32_t md = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)d, vl);
                vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vl);
                vchg = __riscv_vmerge_vxm_i32m1(vchg, 1, mp, vl);
                vchg = __riscv_vmerge_vxm_i32m1(vchg, -1, md, vl);
                vdelta = __riscv_vadd_vv_i32m1(vdelta, vchg, vl);
                __riscv_vse32_v_i32m1((int32_t *)(delta + start), vdelta, vl);
            } else {
                {
                    int start = seg_p;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - start));
                    vint32m1_t vdelta = __riscv_vle32_v_i32m1((const int32_t *)(delta + start), vl);
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)start, vl);
                    vbool32_t mp = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)p, vl);
                    vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vl);
                    vchg = __riscv_vmerge_vxm_i32m1(vchg, 1, mp, vl);
                    vdelta = __riscv_vadd_vv_i32m1(vdelta, vchg, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(delta + start), vdelta, vl);
                }

                {
                    int start = seg_d;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - start));
                    vint32m1_t vdelta = __riscv_vle32_v_i32m1((const int32_t *)(delta + start), vl);
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)start, vl);
                    vbool32_t md = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)d, vl);
                    vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vl);
                    vchg = __riscv_vmerge_vxm_i32m1(vchg, -1, md, vl);
                    vdelta = __riscv_vadd_vv_i32m1(vdelta, vchg, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(delta + start), vdelta, vl);
                }
            }
        }
    }

    int matches = (nonzero_bins == 0) ? 1 : 0;
    long long shift = (long long)pattern_len * (long long)stride;

    for (int start = 0; (long long)start + shift < (long long)data_len; start += stride) {
        int left = data[start];
        int right = data[(long long)start + shift];

        if ((unsigned)left >= 64u || (unsigned)right >= 64u) {
            return matches;
        }

        if (left != right) {
            int before = delta[left];
            if (before == 0) {
                ++nonzero_bins;
            } else if (before == -1) {
                --nonzero_bins;
            }

            before = delta[right];
            if (before == 0) {
                ++nonzero_bins;
            } else if (before == 1) {
                --nonzero_bins;
            }

            int seg_left = (left / seg) * seg;
            int seg_right = (right / seg) * seg;

            if (seg_left == seg_right) {
                int start_bin = seg_left;
                size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - start_bin));
                vint32m1_t vdelta = __riscv_vle32_v_i32m1((const int32_t *)(delta + start_bin), vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)start_bin, vl);
                vbool32_t m_left = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)left, vl);
                vbool32_t m_right = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)right, vl);
                vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vl);
                vchg = __riscv_vmerge_vxm_i32m1(vchg, 1, m_left, vl);
                vchg = __riscv_vmerge_vxm_i32m1(vchg, -1, m_right, vl);
                vdelta = __riscv_vadd_vv_i32m1(vdelta, vchg, vl);
                __riscv_vse32_v_i32m1((int32_t *)(delta + start_bin), vdelta, vl);
            } else {
                {
                    int start_bin = seg_left;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - start_bin));
                    vint32m1_t vdelta = __riscv_vle32_v_i32m1((const int32_t *)(delta + start_bin), vl);
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)start_bin, vl);
                    vbool32_t m_left = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)left, vl);
                    vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vl);
                    vchg = __riscv_vmerge_vxm_i32m1(vchg, 1, m_left, vl);
                    vdelta = __riscv_vadd_vv_i32m1(vdelta, vchg, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(delta + start_bin), vdelta, vl);
                }

                {
                    int start_bin = seg_right;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(64 - start_bin));
                    vint32m1_t vdelta = __riscv_vle32_v_i32m1((const int32_t *)(delta + start_bin), vl);
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)start_bin, vl);
                    vbool32_t m_right = __riscv_vmseq_vx_u32m1_b32(vind, (uint32_t)right, vl);
                    vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vl);
                    vchg = __riscv_vmerge_vxm_i32m1(vchg, -1, m_right, vl);
                    vdelta = __riscv_vadd_vv_i32m1(vdelta, vchg, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(delta + start_bin), vdelta, vl);
                }
            }

            if (nonzero_bins == 0) {
                ++matches;
            }
        } else {
            if (nonzero_bins == 0) {
                ++matches;
            }
        }
    }

    return matches;
}
