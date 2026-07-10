/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2464
 * Dataset record id: teacher::codenet_5958261328878c50_variant_a::grounded_direct_v1
 * sample_id: codenet_5958261328878c50_variant_a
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
int best_strided_subset_sum(const int *arr, int n, int stride, int picks, int start, int limit, unsigned char *used, int partial_sum) {
    if (picks == 0) {
        return partial_sum;
    }
    if (!arr || !used || n <= 0 || stride <= 0 || start < 0) {
        return -1;
    }

    int best = -1;
    for (int i = start; i < n; i += stride) {
        if (used[i]) {
            continue;
        }

        int next_sum = partial_sum + *(arr + i);
        if (next_sum > limit) {
            continue;
        }

        used[i] = 1;
        int candidate = best_strided_subset_sum(arr, n, stride, picks - 1, i + stride, limit, used, next_sum);
        used[i] = 0;

        if (candidate > best) {
            best = candidate;
            if (best == limit) {
                break;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_strided_subset_sum(const int *arr, int n, int stride, int picks, int start, int limit, unsigned char *used, int partial_sum)
{
    if (picks == 0) {
        return partial_sum;
    }
    if (!arr || !used || n <= 0 || stride <= 0 || start < 0) {
        return -1;
    }

    if (start >= n) {
        return -1;
    }

    if (picks == 1) {
        int count = ((n - 1 - start) / stride) + 1;
        ptrdiff_t arr_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        ptrdiff_t used_byte_stride = (ptrdiff_t)stride;

        size_t vl = __riscv_vsetvl_e32m4((size_t)-1);
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vint32m4_t vmax = __riscv_vmv_v_x_i32m4(-1, vl);
        vint32m4_t vzero_i32 = __riscv_vmv_v_x_i32m4(0, vl);
        vuint8m1_t vzero_u8 = __riscv_vmv_v_x_u8m1(0, vl);

        int k = 0;
        while (k < count) {
            uint32_t remain = (uint32_t)(count - k);
            vbool8_t m_active = __riscv_vmsltu_vx_u32m4_b8(vid, remain, vl);
            int base_idx = start + k * stride;

            vint32m4_t vvals =
                __riscv_vlse32_v_i32m4_tum(m_active, vzero_i32, arr + base_idx, arr_byte_stride, vl);
            vint32m4_t vnext = __riscv_vadd_vx_i32m4(vvals, partial_sum, vl);

            vuint8m1_t vused =
                __riscv_vlse8_v_u8m1_tum(m_active, vzero_u8, used + base_idx, used_byte_stride, vl);

            vbool8_t m_unused = __riscv_vmseq_vx_u8m1_b8(vused, 0, vl);
            vbool8_t m_ok = __riscv_vmsle_vx_i32m4_b8(vnext, limit, vl);
            vbool8_t m_valid = __riscv_vmand_mm_b8(m_active, __riscv_vmand_mm_b8(m_unused, m_ok, vl), vl);

            vbool8_t m_invalid = __riscv_vmnot_m_b8(m_valid, vl);
            vint32m4_t vcand = __riscv_vmerge_vxm_i32m4(vnext, -1, m_invalid, vl);
            vmax = __riscv_vmax_vv_i32m4(vmax, vcand, vl);

            k += (int)vl;
        }

        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(-1, vl1);
        vint32m1_t vreduced = __riscv_vredmax_vs_i32m4_i32m1(vmax, vinit, vl);
        int32_t best;
        __riscv_vse32_v_i32m1(&best, vreduced, vl1);
        return (int)best;
    }

    int best = -1;
    for (int i = start; i < n; i += stride) {
        if (used[i]) {
            continue;
        }

        int next_sum = partial_sum + *(arr + i);
        if (next_sum > limit) {
            continue;
        }

        used[i] = 1;
        int candidate =
            best_strided_subset_sum(arr, n, stride, picks - 1, i + stride, limit, used, next_sum);
        used[i] = 0;

        if (candidate > best) {
            best = candidate;
            if (best == limit) {
                break;
            }
        }
    }

    return best;
}
