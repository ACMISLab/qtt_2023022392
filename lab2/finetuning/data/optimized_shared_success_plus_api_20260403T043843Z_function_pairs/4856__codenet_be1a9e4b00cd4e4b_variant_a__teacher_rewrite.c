/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4856
 * Dataset record id: teacher::codenet_be1a9e4b00cd4e4b_variant_a::grounded_direct_v1
 * sample_id: codenet_be1a9e4b00cd4e4b_variant_a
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
int count_strided_quadruple_hits(const int *data, int length, int stride, int target, int *residual_bins, int bin_count) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int hits = 0;

    for (int i = 0; i < length; i += stride) {
        const int *pi = data + i;
        for (int j = i + stride; j < length; j += stride) {
            const int *pj = data + j;
            int sum_ij = *pi + *pj;

            for (int k = j + stride; k < length; k += stride) {
                const int *pk = data + k;
                int sum_ijk = sum_ij + *pk;

                for (int t = k + stride; t < length; t += stride) {
                    int sum = sum_ijk + data[t];
                    int diff = sum - target;

                    if (diff == 0) {
                        hits++;
                        if (residual_bins != 0 && bin_count > 0) {
                            residual_bins[0] += 1;
                        }
                    } else if (residual_bins != 0 && bin_count > 0) {
                        int mag = diff < 0 ? -diff : diff;
                        int bin = mag % bin_count;
                        if (diff > 0) {
                            residual_bins[bin] += 1;
                        } else {
                            residual_bins[bin_count - 1 - bin] += 1;
                        }
                    }
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_hits(const int *data, int length, int stride, int target, int *residual_bins, int bin_count)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int hits = 0;
    int use_bins = (residual_bins != 0 && bin_count > 0);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (!use_bins) {
        for (int i = 0; i < length; i += stride) {
            const int *pi = data + i;
            for (int j = i + stride; j < length; j += stride) {
                const int *pj = data + j;
                int sum_ij = *pi + *pj;

                for (int k = j + stride; k < length; k += stride) {
                    int sum_ijk = sum_ij + data[k];
                    int t_start = k + stride;
                    if (t_start >= length) {
                        continue;
                    }

                    int count = ((length - 1 - t_start) / stride) + 1;
                    int processed = 0;
                    int base = sum_ijk - target;

                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    while (processed < count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
                        const int32_t *pt = (const int32_t *)(data + t_start + processed * stride);
                        vint32m1_t vt = __riscv_vlse32_v_i32m1(pt, byte_stride, vl);
                        vint32m1_t vdiff = __riscv_vadd_vx_i32m1(vt, base, vl);
                        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);
                        vacc = __riscv_vadd_vx_i32m1_m(mzero, vacc, 1, vl);
                        processed += (int)vl;
                    }

                    __riscv_vsetvl_e32m1(vlmax);
                    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
                    hits += __riscv_vmv_x_s_i32m1_i32(vs);
                }
            }
        }
    } else {
        for (int i = 0; i < length; i += stride) {
            const int *pi = data + i;
            for (int j = i + stride; j < length; j += stride) {
                const int *pj = data + j;
                int sum_ij = *pi + *pj;

                for (int k = j + stride; k < length; k += stride) {
                    const int *pk = data + k;
                    int sum_ijk = sum_ij + *pk;

                    for (int t = k + stride; t < length; t += stride) {
                        int sum = sum_ijk + data[t];
                        int diff = sum - target;

                        if (diff == 0) {
                            hits++;
                            residual_bins[0] += 1;
                        } else {
                            int mag = diff < 0 ? -diff : diff;
                            int bin = mag % bin_count;
                            if (diff > 0) {
                                residual_bins[bin] += 1;
                            } else {
                                residual_bins[bin_count - 1 - bin] += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    return hits;
}
