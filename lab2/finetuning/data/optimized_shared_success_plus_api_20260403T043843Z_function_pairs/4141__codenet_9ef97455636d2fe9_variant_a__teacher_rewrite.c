/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4141
 * Dataset record id: teacher::codenet_9ef97455636d2fe9_variant_a::grounded_direct_v1
 * sample_id: codenet_9ef97455636d2fe9_variant_a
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
int count_stride_quad_sums(const int *values, int length, int stride, int target, int *histogram, int hist_len) {
    if (values == 0 || histogram == 0 || length <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    int matches = 0;

    for (int i = 0; i < length; i += stride) {
        int vi = values[i];

        for (int b = 0; b < 10; ++b) {
            int j = i + b * stride;
            if (j >= length) {
                break;
            }

            int vij = vi + values[j];

            for (int c = 0; c < 10; ++c) {
                int k = j + c;
                if (k >= length) {
                    break;
                }

                int vijk = vij + values[k];

                for (int d = 0; d < 10; ++d) {
                    int l = k + d * stride;
                    if (l >= length) {
                        break;
                    }

                    int sum = vijk + values[l];
                    int bin = (b + c + d) % hist_len;

                    if (sum == target) {
                        ++matches;
                        histogram[bin] += 1;
                    } else if (sum < target) {
                        histogram[bin] -= (target - sum) & 1;
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_quad_sums(const int *values, int length, int stride, int target, int *histogram, int hist_len)
{
    if (values == 0 || histogram == 0 || length <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    int matches = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < length; i += stride) {
        int vi = values[i];

        for (int b = 0; b < 10; ++b) {
            int j = i + b * stride;
            if (j >= length) {
                break;
            }

            int vij = vi + values[j];

            for (int c = 0; c < 10; ++c) {
                int k = j + c;
                if (k >= length) {
                    break;
                }

                int vijk = vij + values[k];
                int max_d = ((length - 1 - k) / stride) + 1;
                if (max_d > 10) {
                    max_d = 10;
                }

                if (hist_len <= 3) {
                    for (int d = 0; d < max_d; ++d) {
                        int l = k + d * stride;
                        int sum = vijk + values[l];
                        int bin = (b + c + d) % hist_len;

                        if (sum == target) {
                            ++matches;
                            histogram[bin] += 1;
                        } else if (sum < target) {
                            histogram[bin] -= (target - sum) & 1;
                        }
                    }
                } else {
                    for (int d = 0; d < max_d;) {
                        int remaining_d = max_d - d;
                        int base_bin = (b + c + d) % hist_len;
                        int chunk = hist_len - base_bin;
                        if (chunk > remaining_d) {
                            chunk = remaining_d;
                        }

                        size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);
                        const int *base = values + k + d * stride;
                        vint32m1_t vlane = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                        vint32m1_t vsum = __riscv_vadd_vx_i32m1(vlane, vijk, vl);

                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                        matches += (int)__riscv_vcpop_m_b32(meq, vl);

                        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vsum, target, vl);
                        vint32m1_t vxor = __riscv_vxor_vx_i32m1(vsum, target, vl);
                        vint32m1_t vpar = __riscv_vand_vx_i32m1(vxor, 1, vl);
                        vbool32_t mpar = __riscv_vmsne_vx_i32m1_b32(vpar, 0, vl);
                        vbool32_t mdec = __riscv_vmand_mm_b32(mlt, mpar, vl);

                        vint32m1_t vh =
                            __riscv_vle32_v_i32m1((const int32_t *)(histogram + base_bin), vl);
                        vh = __riscv_vadd_vx_i32m1_m(meq, vh, 1, vl);
                        vh = __riscv_vsub_vx_i32m1_m(mdec, vh, 1, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(histogram + base_bin), vh, vl);

                        d += (int)vl;
                    }
                }
            }
        }
    }

    return matches;
}
