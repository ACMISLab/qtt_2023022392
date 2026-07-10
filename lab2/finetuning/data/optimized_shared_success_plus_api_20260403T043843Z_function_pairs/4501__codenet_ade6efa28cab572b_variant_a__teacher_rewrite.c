/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4501
 * Dataset record id: teacher::codenet_ade6efa28cab572b_variant_a::grounded_direct_v1
 * sample_id: codenet_ade6efa28cab572b_variant_a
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
int max_unique_stride_score(const unsigned char *arr, int n, int stride, const int *weights) {
    if (arr == 0 || weights == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int freq[256];
    int k = 0;
    while (k < 256) {
        freq[k] = 0;
        k++;
    }

    int left = 0;
    int right = 0;
    int current_score = 0;
    int best_score = 0;

    while (right < n) {
        unsigned char v = arr[right * stride];
        freq[v] += 1;
        current_score += weights[v];

        while (freq[v] > 1 && left <= right) {
            unsigned char out = arr[left * stride];
            freq[out] -= 1;
            current_score -= weights[out];
            left++;
        }

        if (current_score > best_score) {
            best_score = current_score;
        }

        right++;
    }

    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_unique_stride_score(const unsigned char *arr, int n, int stride, const int *weights)
{
    if (arr == 0 || weights == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    uint8_t present[256];
    for (int i = 0; i < 256;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(256 - i));
        vuint8m1_t zeros = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        __riscv_vse8_v_u8m1(present + i, zeros, vl);
        i += (int)vl;
    }

    unsigned char window[256];
    int head = 0;
    int size = 0;
    int current_score = 0;
    int best_score = 0;

    const unsigned char *p = arr;
    for (int right = 0; right < n; ++right, p += stride) {
        unsigned char v = *p;

        if (!present[v]) {
            present[v] = 1;
            window[(head + size) & 255] = v;
            size++;
            current_score += weights[(int)v];
            if (current_score > best_score) {
                best_score = current_score;
            }
            continue;
        }

        int seg1_len = size;
        int head_to_end = 256 - head;
        if (seg1_len > head_to_end) {
            seg1_len = head_to_end;
        }
        int seg2_len = size - seg1_len;

        int pos = -1;
        {
            int off = 0;
            while (off < seg1_len) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(seg1_len - off));
                vuint8m1_t vw = __riscv_vle8_v_u8m1(window + head + off, vl);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vw, (uint8_t)v, vl);
                long ppos = __riscv_vfirst_m_b8(m, vl);
                if (ppos >= 0) {
                    pos = off + (int)ppos;
                    break;
                }
                off += (int)vl;
            }
        }
        if (pos < 0 && seg2_len > 0) {
            int off = 0;
            while (off < seg2_len) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(seg2_len - off));
                vuint8m1_t vw = __riscv_vle8_v_u8m1(window + off, vl);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vw, (uint8_t)v, vl);
                long ppos = __riscv_vfirst_m_b8(m, vl);
                if (ppos >= 0) {
                    pos = seg1_len + off + (int)ppos;
                    break;
                }
                off += (int)vl;
            }
        }
        if (pos < 0) {
            pos = 0;
        }

        int remove_count = pos + 1;

        size_t vlmax = __riscv_vsetvl_e32m4(256);
        vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

        int rem1 = remove_count;
        if (rem1 > seg1_len) {
            rem1 = seg1_len;
        }
        int rem2 = remove_count - rem1;

        const int32_t *wbase = (const int32_t *)weights;
        uint8_t *present_base = present;

        int off = 0;
        while (off < rem1) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(rem1 - off));
            vuint8m1_t vvals = __riscv_vle8_v_u8m1(window + head + off, vl);
            vuint32m4_t vidx = __riscv_vzext_vf4_u32m4(vvals, vl);

            __riscv_vsuxei32_v_u8m1(present_base, vidx, __riscv_vmv_v_x_u8m1(0, vl), vl);

            vuint32m4_t voff = __riscv_vsll_vx_u32m4(vidx, 2, vl);
            vint32m4_t vw = __riscv_vluxei32_v_i32m4(wbase, voff, vl);
            vacc = __riscv_vadd_vv_i32m4(vacc, vw, vl);
            off += (int)vl;
        }

        off = 0;
        while (off < rem2) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(rem2 - off));
            vuint8m1_t vvals = __riscv_vle8_v_u8m1(window + off, vl);
            vuint32m4_t vidx = __riscv_vzext_vf4_u32m4(vvals, vl);

            __riscv_vsuxei32_v_u8m1(present_base, vidx, __riscv_vmv_v_x_u8m1(0, vl), vl);

            vuint32m4_t voff = __riscv_vsll_vx_u32m4(vidx, 2, vl);
            vint32m4_t vw = __riscv_vluxei32_v_i32m4(wbase, voff, vl);
            vacc = __riscv_vadd_vv_i32m4(vacc, vw, vl);
            off += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vinit, vlmax);
        int sum_removed = __riscv_vmv_x_s_i32m1_i32(vred);

        current_score -= sum_removed;
        head = (head + remove_count) & 255;
        size -= remove_count;

        present[v] = 1;
        window[(head + size) & 255] = v;
        size++;
        current_score += weights[(int)v];
        if (current_score > best_score) {
            best_score = current_score;
        }
    }

    return best_score;
}
