/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4869
 * Dataset record id: teacher::codenet_be9ba4571d1dbf8b_variant_a::grounded_direct_v1
 * sample_id: codenet_be9ba4571d1dbf8b_variant_a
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
int closest_strided_triplet(const int *arr, int n, int stride, int target) {
    int i, j, k;
    int best_sum, best_diff;

    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    i = 0;
    j = i + stride;
    k = j + stride;
    if (k >= n) {
        int fallback = 0;
        for (i = 0; i < n; i += stride) {
            fallback += arr[i];
        }
        return fallback;
    }

    best_sum = arr[i] + arr[j] + arr[k];
    best_diff = target - best_sum;
    if (best_diff < 0) {
        best_diff = -best_diff;
    }

    for (i = 0; i < n; i += stride) {
        const int *pi = arr + i;
        for (j = i + stride; j < n; j += stride) {
            const int *pj = arr + j;
            for (k = j + stride; k < n; k += stride) {
                int sum = *pi + *pj + arr[k];
                int diff = target - sum;
                if (diff < 0) {
                    diff = -diff;
                }

                if (diff < best_diff || (diff == best_diff && sum > best_sum)) {
                    best_diff = diff;
                    best_sum = sum;
                    if (best_diff == 0) {
                        return best_sum;
                    }
                }
            }
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int closest_strided_triplet(const int *arr, int n, int stride, int target)
{
    int i, j, k;
    int best_sum, best_diff;

    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    i = 0;
    j = i + stride;
    k = j + stride;
    if (k >= n) {
        int fallback = 0;
        for (i = 0; i < n; i += stride) {
            fallback += arr[i];
        }
        return fallback;
    }

    best_sum = arr[i] + arr[j] + arr[k];
    best_diff = target - best_sum;
    if (best_diff < 0) {
        best_diff = -best_diff;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int i32_max = 0x7fffffff;
    const int i32_min = (int)0x80000000u;
    const int stride_is_one = (stride == 1);

    for (i = 0; i < n; i += stride) {
        int ai = arr[i];
        for (j = i + stride; j < n; j += stride) {
            int base_sum = ai + arr[j];
            k = j + stride;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
            vint32m1_t vbest_diff = __riscv_vmv_v_x_i32m1(i32_max, vlmax);
            vint32m1_t vbest_sum = __riscv_vmv_v_x_i32m1(i32_min, vlmax);

            while (k < n) {
                int remain = ((n - 1 - k) / stride) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

                vint32m1_t vk = stride_is_one ? __riscv_vle32_v_i32m1((const int32_t *)(arr + k), vl)
                                              : __riscv_vlse32_v_i32m1((const int32_t *)(arr + k), byte_stride, vl);

                vint32m1_t vsum = __riscv_vadd_vx_i32m1(vk, base_sum, vl);

                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsum, target, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

                vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vdiff, vbest_diff, vl);
                vbest_diff = __riscv_vmerge_vvm_i32m1(vbest_diff, vdiff, m_lt, vl);
                vbest_sum = __riscv_vmerge_vvm_i32m1(vbest_sum, vsum, m_lt, vl);

                vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vdiff, vbest_diff, vl);
                vint32m1_t vfill = __riscv_vmv_v_x_i32m1(i32_min, vl);
                vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vfill, vsum, m_eq, vl);
                vbool32_t m_tie = __riscv_vmsgt_vv_i32m1_b32(vcand, vbest_sum, vl);
                vbest_sum = __riscv_vmerge_vvm_i32m1(vbest_sum, vsum, m_tie, vl);

                k += (int)vl * stride;
            }

            size_t vlred = __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(i32_max, vlred);
            vint32m1_t vmin = __riscv_vredmin_vs_i32m1_i32m1(vbest_diff, vmin_init, vlred);
            int best_ij_diff = __riscv_vmv_x_s_i32m1_i32(vmin);

            vbool32_t m_min = __riscv_vmseq_vx_i32m1_b32(vbest_diff, best_ij_diff, vlred);
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(i32_min, vlred);
            vint32m1_t vcand_sum = __riscv_vmerge_vvm_i32m1(vfill, vbest_sum, m_min, vlred);
            vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(i32_min, vlred);
            vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(vcand_sum, vmax_init, vlred);
            int best_ij_sum = __riscv_vmv_x_s_i32m1_i32(vmax);

            if (best_ij_diff < best_diff || (best_ij_diff == best_diff && best_ij_sum > best_sum)) {
                best_diff = best_ij_diff;
                best_sum = best_ij_sum;
                if (best_diff == 0) {
                    return best_sum;
                }
            }
        }
    }

    return best_sum;
}
