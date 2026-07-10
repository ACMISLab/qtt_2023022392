/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1049
 * Dataset record id: teacher::codenet_250cd1a2bf0abf58_variant_a::grounded_direct_v1
 * sample_id: codenet_250cd1a2bf0abf58_variant_a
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
int accumulate_quadruple_profile(const int *sorted_vals, int n, int stride, int target, int *profile, int profile_len) {
    if (sorted_vals == 0 || profile == 0 || n <= 0 || stride <= 0 || profile_len <= 0) {
        return 0;
    }

    int matches = 0;

    for (int i = 0; i < n; i += stride) {
        int vi = *(sorted_vals + i);
        if (vi > target) {
            break;
        }

        for (int j = i; j < n; j += stride) {
            int vij = vi + *(sorted_vals + j);
            if (vij > target) {
                break;
            }

            for (int k = j; k < n; k += stride) {
                int vijk = vij + *(sorted_vals + k);
                if (vijk > target) {
                    break;
                }

                for (int l = k; l < n; l += stride) {
                    int sum = vijk + *(sorted_vals + l);
                    if (sum == target) {
                        int span = (l - i) / stride;
                        int bucket = (span < profile_len) ? span : (profile_len - 1);
                        int compactness = (*(sorted_vals + l) - vi) + 1;
                        if (compactness < 1) {
                            compactness = 1;
                        }
                        profile[bucket] += compactness;
                        matches += 1;
                    } else if (sum > target) {
                        break;
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_quadruple_profile(const int *sorted_vals, int n, int stride, int target, int *profile, int profile_len)
{
    if (sorted_vals == 0 || profile == 0 || n <= 0 || stride <= 0 || profile_len <= 0) {
        return 0;
    }

    int matches = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int vi = *(sorted_vals + i);
        if (vi > target) {
            break;
        }

        for (int j = i; j < n; j += stride) {
            int vij = vi + *(sorted_vals + j);
            if (vij > target) {
                break;
            }

                for (int k = j; k < n; k += stride) {
                    int vijk = vij + *(sorted_vals + k);
                    if (vijk > target) {
                        break;
                    }

                    int l = k;
                    while (l < n) {
                        int remaining = (n - l + stride - 1) / stride;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                        vint32m1_t vvals = __riscv_vlse32_v_i32m1(sorted_vals + l, byte_stride, vl);
                        vint32m1_t vsums = __riscv_vadd_vx_i32m1(vvals, vijk, vl);

                        vbool32_t gt_mask = __riscv_vmsgt_vx_i32m1_b32(vsums, target, vl);
                        long first_gt = __riscv_vfirst_m_b32(gt_mask, vl);

                        size_t vl_process = vl;
                        int stop_l = 0;
                        if (first_gt >= 0) {
                            vl_process = (size_t)first_gt;
                            stop_l = 1;
                        }

                        if (vl_process) {
                            vuint32m1_t vid = __riscv_vid_v_u32m1(vl_process);
                            vbool32_t eq_mask = __riscv_vmseq_vx_i32m1_b32(vsums, target, vl_process);
                            int span_base = (l - i) / stride;

                            while (1) {
                                long lane = __riscv_vfirst_m_b32(eq_mask, vl_process);
                                if (lane < 0) {
                                    break;
                                }

                                int li = l + (int)lane * stride;
                                int span = span_base + (int)lane;
                                int bucket = (span < profile_len) ? span : (profile_len - 1);
                                int vval = *(sorted_vals + li);
                                int compactness = (vval - vi) + 1;
                                if (compactness < 1) {
                                    compactness = 1;
                                }
                                profile[bucket] += compactness;
                                matches += 1;

                                vbool32_t after = __riscv_vmsgtu_vx_u32m1_b32(vid, (unsigned long)lane, vl_process);
                                eq_mask = __riscv_vmand_mm_b32(eq_mask, after, vl_process);
                            }
                        }

                        if (stop_l) {
                            break;
                        }
                        l += (int)vl * stride;
                    }
                }
            }
        }

    return matches;
}
