/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3744
 * Dataset record id: teacher::codenet_900be4b4845adc72_variant_a::grounded_direct_v1
 * sample_id: codenet_900be4b4845adc72_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int select_strided_peaks(const int *data, int n, int stride, int min_gap, int threshold, unsigned char *marks, long long *sum_out) {
    if (!data || !marks || n <= 0 || stride <= 0 || min_gap < 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        marks[i] = 0;
    }

    long long sum = 0;
    int count = 0;

    for (int lane = 0; lane < stride; ++lane) {
        int last_pick = -min_gap - 1;
        int i = lane;
        while (i < n) {
            const int *cur = data + i;
            int v = *cur;
            int prev = (i - stride >= 0) ? *(cur - stride) : v;
            int next = (i + stride < n) ? *(cur + stride) : v;

            if (v >= threshold && v >= prev && v > next && (i - last_pick) > min_gap) {
                marks[i] = 1;
                sum += v;
                ++count;
                last_pick = i;
            }

            i += stride;
        }
    }

    for (int i = 1; i < n; ++i) {
        if (marks[i - 1] && marks[i]) {
            if (data[i] > data[i - 1]) {
                marks[i - 1] = 0;
                sum -= data[i - 1];
            } else {
                marks[i] = 0;
                sum -= data[i];
            }
            --count;
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_strided_peaks(const int *data, int n, int stride, int min_gap, int threshold,
                         unsigned char *marks, long long *sum_out)
{
    if (!data || !marks || n <= 0 || stride <= 0 || min_gap < 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(marks + i), v0, vl);
        i += (int)vl;
    }

    long long sum = 0;
    int count = 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int min_steps = min_gap / stride + 1;

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        const int lane_len = (n - 1 - lane) / stride + 1;
        int last_k = -min_steps;

        {
            const int idx0 = lane;
            const int v0 = data[idx0];
            const int next0 = (idx0 + stride < n) ? data[idx0 + stride] : v0;
            if (v0 >= threshold && v0 > next0) {
                marks[idx0] = 1;
                sum += (long long)v0;
                ++count;
                last_k = 0;
            }
        }

        int k = 1;
        const int k_end = lane_len - 2;
        while (k <= k_end) {
            const int remaining = k_end - k + 1;
            size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);

            const int base_idx = lane + k * stride;
            vint32m4_t vcur = __riscv_vlse32_v_i32m4((const int32_t *)(data + base_idx), byte_stride, vl);
            vint32m4_t vprev = __riscv_vlse32_v_i32m4((const int32_t *)(data + base_idx - stride), byte_stride, vl);
            vint32m4_t vnext = __riscv_vlse32_v_i32m4((const int32_t *)(data + base_idx + stride), byte_stride, vl);

            vbool8_t m_thr = __riscv_vmsge_vx_i32m4_b8(vcur, threshold, vl);

            vint32m4_t dprev = __riscv_vsub_vv_i32m4(vcur, vprev, vl);
            vbool8_t m_ge_prev = __riscv_vmsge_vx_i32m4_b8(dprev, 0, vl);

            vint32m4_t dnext = __riscv_vsub_vv_i32m4(vcur, vnext, vl);
            vbool8_t m_gt_next = __riscv_vmsgt_vx_i32m4_b8(dnext, 0, vl);

            vbool8_t mcand = __riscv_vmand_mm_b8(m_thr, m_ge_prev, vl);
            mcand = __riscv_vmand_mm_b8(mcand, m_gt_next, vl);

            const int base_k = k;
            int local_min_j = (last_k + min_steps) - base_k;
            if (local_min_j < 0) {
                local_min_j = 0;
            }

            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            for (;;) {
                vbool8_t allowed = mcand;
                if (local_min_j > 0) {
                    vbool8_t m_ge_j = __riscv_vmsgeu_vx_u32m4_b8(vid, (uint32_t)local_min_j, vl);
                    allowed = __riscv_vmand_mm_b8(allowed, m_ge_j, vl);
                }

                long pos = __riscv_vfirst_m_b8(allowed, vl);
                if (pos < 0) {
                    break;
                }

                const int abs_idx = base_idx + (int)pos * stride;
                marks[abs_idx] = 1;
                sum += (long long)data[abs_idx];
                ++count;

                last_k = base_k + (int)pos;
                local_min_j = (int)pos + min_steps;
                if (local_min_j >= (int)vl) {
                    break;
                }
            }

            k += (int)vl;
        }
    }

    for (int i = 1; i < n; ++i) {
        if (marks[i - 1] && marks[i]) {
            if (data[i] > data[i - 1]) {
                marks[i - 1] = 0;
                sum -= data[i - 1];
            } else {
                marks[i] = 0;
                sum -= data[i];
            }
            --count;
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return count;
}
