/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2881
 * Dataset record id: teacher::codenet_6a139fc0237a8a43_variant_a::grounded_direct_v1
 * sample_id: codenet_6a139fc0237a8a43_variant_a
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
int blend_stride_streams(const int *nums1, int nums1_size,
                         const int *nums2, int nums2_size,
                         int *out, int out_size,
                         int stride, int threshold)
{
    if (nums1 == 0 || nums2 == 0 || out == 0 || nums1_size < 0 || nums2_size < 0 || out_size <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (threshold < 0) {
        threshold = 0;
    }

    int i = 0;
    int j = 0;
    int k = 0;
    int score = 0;

    while (i < nums1_size && j < nums2_size && k < out_size) {
        int a = nums1[i];
        int b = nums2[j];
        int mixed;

        if (a <= b) {
            mixed = b - ((b - a) / 2);
            i += 1;
            j += stride;
        } else {
            mixed = a - ((a - b) / 2);
            j += 1;
            i += stride;
        }

        if (mixed > threshold) {
            mixed -= threshold;
        } else if (mixed < -threshold) {
            mixed += threshold;
        }

        out[k] = mixed;
        score += ((k & 1) == 0) ? mixed : -mixed;
        k++;
    }

    while (i < nums1_size && k < out_size) {
        int mixed = nums1[i] - (k > 0 ? out[k - 1] : 0);
        if (mixed < 0) {
            mixed = -mixed;
        }
        out[k] = mixed;
        score += mixed;
        i += stride;
        k++;
    }

    while (j < nums2_size && k < out_size) {
        int mixed = nums2[j] + (k > 0 ? out[k - 1] : 0);
        if (mixed > threshold) {
            mixed = threshold;
        } else if (mixed < -threshold) {
            mixed = -threshold;
        }
        out[k] = mixed;
        score -= mixed;
        j += stride;
        k++;
    }

    int sparse_reduce = 0;
    int p = 0;
    while (p < k) {
        if ((out[p] & 1) == 0) {
            sparse_reduce += out[p];
        } else {
            sparse_reduce -= out[p];
        }
        p += stride;
    }

    return score + sparse_reduce;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blend_stride_streams(const int *nums1, int nums1_size, const int *nums2, int nums2_size, int *out, int out_size, int stride, int threshold)
{
    if (nums1 == 0 || nums2 == 0 || out == 0 || nums1_size < 0 || nums2_size < 0 || out_size <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (threshold < 0) {
        threshold = 0;
    }

    int i = 0;
    int j = 0;
    int k = 0;
    int score = 0;

    while (i < nums1_size && j < nums2_size && k < out_size) {
        int a = nums1[i];
        int b = nums2[j];
        int mixed;

        if (a <= b) {
            mixed = b - ((b - a) / 2);
            i += 1;
            j += stride;
        } else {
            mixed = a - ((a - b) / 2);
            j += 1;
            i += stride;
        }

        if (mixed > threshold) {
            mixed -= threshold;
        } else if (mixed < -threshold) {
            mixed += threshold;
        }

        out[k] = mixed;
        score += ((k & 1) == 0) ? mixed : -mixed;
        k++;
    }

    while (i < nums1_size && k < out_size) {
        int mixed = nums1[i] - (k > 0 ? out[k - 1] : 0);
        if (mixed < 0) {
            mixed = -mixed;
        }
        out[k] = mixed;
        score += mixed;
        i += stride;
        k++;
    }

    while (j < nums2_size && k < out_size) {
        int mixed = nums2[j] + (k > 0 ? out[k - 1] : 0);
        if (mixed > threshold) {
            mixed = threshold;
        } else if (mixed < -threshold) {
            mixed = -threshold;
        }
        out[k] = mixed;
        score -= mixed;
        j += stride;
        k++;
    }

    int sparse_reduce = 0;
    int p = 0;
    int elem_count = (k + stride - 1) / stride;
    if (elem_count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)elem_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int vlmax_i = (int)vlmax;
        int scalar_tail = 0;

        while (p < k) {
            int remain = k - p;
            int lane_count = (remain + stride - 1) / stride;
            if (lane_count < vlmax_i) {
                break;
            }

            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(out + p), byte_stride, vlmax);
            vint32m1_t vodd = __riscv_vand_vx_i32m1(v, 1, vlmax);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vlmax);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vlmax);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(v, vneg, modd, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);

            p += vlmax_i * stride;
        }

        for (; p < k; p += stride) {
            int val = out[p];
            scalar_tail += (val & 1) ? -val : val;
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sparse_reduce = __riscv_vmv_x_s_i32m1_i32(vsum) + scalar_tail;
    }

    return score + sparse_reduce;
}
