/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4145
 * Dataset record id: teacher::codenet_9f153dfb6de57141_variant_a::grounded_direct_v1
 * sample_id: codenet_9f153dfb6de57141_variant_a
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
int find_dominant_strided_value(const int *data, int length, int stride, int bias, int *hot_mask) {
    int freq[101];
    int i;

    for (i = 0; i <= 100; ++i) {
        freq[i] = 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int seen = 0;
    for (i = 0; i < length; i += stride) {
        const int *ptr = data + i;
        int v = *ptr;
        if (v >= 1 && v <= 100) {
            int add = 1;
            if (((i / stride) & 1) && bias > 0) {
                add += 1;
            }
            freq[v] += add;
            seen += 1;
        }
    }

    int best_value = -1;
    int best_score = -1;
    for (i = 1; i <= 100; ++i) {
        int score = freq[i];
        if (score > best_score) {
            best_score = score;
            best_value = i;
        }
    }

    if (hot_mask != 0) {
        for (i = 1; i <= 100; ++i) {
            hot_mask[i - 1] = (best_score > 0 && freq[i] * 2 >= best_score) ? 1 : 0;
        }
    }

    return seen > 0 ? best_value : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_dominant_strided_value(const int *data, int length, int stride, int bias, int *hot_mask)
{
    int freq[101];
    int i;
    for (i = 0; i <= 100; ++i) {
        freq[i] = 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int seen = 0;
    int count = (length > 0) ? ((length - 1) / stride + 1) : 0;
    const int bias_pos = (bias > 0);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int j = 0; j < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)j * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_ge1 = __riscv_vmsge_vx_i32m1_b32(vs, 1, vl);
        vbool32_t m_le100 = __riscv_vmsle_vx_i32m1_b32(vs, 100, vl);
        vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge1, m_le100, vl);

        seen += (int)__riscv_vcpop_m_b32(m_valid, vl);

        if (bias_pos) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (unsigned int)j, vl);
            vuint32m1_t idx1 = __riscv_vand_vx_u32m1(idx, 1u, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(idx1, 0u, vl);

            for (int val = 1; val <= 100; ++val) {
                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, val, vl);
                vbool32_t m_val = __riscv_vmand_mm_b32(m_eq, m_valid, vl);
                size_t cnt = __riscv_vcpop_m_b32(m_val, vl);
                if (cnt != 0) {
                    vbool32_t m_val_odd = __riscv_vmand_mm_b32(m_val, m_odd, vl);
                    size_t cnt_odd = __riscv_vcpop_m_b32(m_val_odd, vl);
                    freq[val] += (int)(cnt + cnt_odd);
                }
            }
        } else {
            for (int val = 1; val <= 100; ++val) {
                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, val, vl);
                vbool32_t m_val = __riscv_vmand_mm_b32(m_eq, m_valid, vl);
                freq[val] += (int)__riscv_vcpop_m_b32(m_val, vl);
            }
        }

        j += (int)vl;
    }

    int best_value = -1;
    int best_score = -1;
    for (i = 1; i <= 100; ++i) {
        int score = freq[i];
        if (score > best_score) {
            best_score = score;
            best_value = i;
        }
    }

    if (hot_mask != 0) {
        for (i = 1; i <= 100; ++i) {
            hot_mask[i - 1] = (best_score > 0 && freq[i] * 2 >= best_score) ? 1 : 0;
        }
    }

    return seen > 0 ? best_value : -1;
}
