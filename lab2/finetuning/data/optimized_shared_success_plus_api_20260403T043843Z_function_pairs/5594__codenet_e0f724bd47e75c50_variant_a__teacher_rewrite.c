/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5594
 * Dataset record id: teacher::codenet_e0f724bd47e75c50_variant_a::grounded_direct_v1
 * sample_id: codenet_e0f724bd47e75c50_variant_a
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
int select_stride_quadruple_sums(const int *arr, int len, int stride, int target, int *selected_idx, int max_selected) {
    int selected = 0;
    if (arr == 0 || selected_idx == 0 || len <= 0 || stride <= 0 || max_selected <= 0) {
        return 0;
    }

    for (int start = 0; start + 3 * stride < len; ++start) {
        int window_sum = 0;
        for (int k = 0; k < 4; ++k) {
            window_sum += arr[start + k * stride];
        }

        if (window_sum == target) {
            selected_idx[selected] = start;
            ++selected;
            if (selected == max_selected) {
                break;
            }
        }
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_quadruple_sums(const int *arr, int len, int stride, int target,
                                int *selected_idx, int max_selected)
{
    int selected = 0;
    if (arr == 0 || selected_idx == 0 || len <= 0 || stride <= 0 ||
        max_selected <= 0) {
        return 0;
    }

    int limit = len - 3 * stride;
    if (limit <= 0) {
        return 0;
    }

    int i = 0;
    while (i < limit && selected < max_selected) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));

        const int32_t *p0 = (const int32_t *)(arr + i);
        const int32_t *p1 = (const int32_t *)(arr + i + stride);
        const int32_t *p2 = (const int32_t *)(arr + i + 2 * stride);
        const int32_t *p3 = (const int32_t *)(arr + i + 3 * stride);

        vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(p3, vl);

        vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
        vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
        vint32m1_t sum = __riscv_vadd_vv_i32m1(s01, s23, vl);

        vbool32_t match = __riscv_vmseq_vx_i32m1_b32(sum, (int32_t)target, vl);
        size_t mcount = __riscv_vcpop_m_b32(match, vl);
        if (mcount) {
            int remaining = max_selected - selected;
            int to_store = ((size_t)remaining < mcount) ? remaining : (int)mcount;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t packed = __riscv_vcompress_vm_u32m1(vind, match, vl);

            __riscv_vse32_v_u32m1((uint32_t *)(selected_idx + selected), packed,
                                 (size_t)to_store);
            selected += to_store;
            if (selected >= max_selected) {
                return selected;
            }
        }

        i += (int)vl;
    }

    return selected;
}
