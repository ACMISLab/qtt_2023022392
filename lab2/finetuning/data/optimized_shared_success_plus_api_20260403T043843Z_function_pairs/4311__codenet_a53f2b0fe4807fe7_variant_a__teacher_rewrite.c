/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4311
 * Dataset record id: teacher::codenet_a53f2b0fe4807fe7_variant_a::grounded_direct_v1
 * sample_id: codenet_a53f2b0fe4807fe7_variant_a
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
int count_strided_quadruples(const int *values, int length, int target, int stride, int *bins, int bin_count) {
    int hits = 0;
    int i, j, k, l;

    if (!values || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < length; i += stride) {
        int vi = values[i];
        for (j = i + stride; j < length; j += stride) {
            int vij = vi + values[j];
            for (k = j + stride; k < length; k += stride) {
                int vijk = vij + values[k];
                for (l = k + stride; l < length; l += stride) {
                    if (vijk + values[l] == target) {
                        hits += 1;
                        if (bins && bin_count > 0) {
                            int pos = (i + j + k + l) % bin_count;
                            bins[pos] += 1;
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
int count_strided_quadruples(const int *values, int length, int target, int stride, int *bins, int bin_count)
{
    int hits = 0;

    if (!values || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int do_bins = (bins && bin_count > 0);
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < length; i += stride) {
        const int vi = values[i];
        for (int j = i + stride; j < length; j += stride) {
            const int vij = vi + values[j];
            for (int k = j + stride; k < length; k += stride) {
                const int vijk = vij + values[k];
                const int l_start = k + stride;
                if (l_start >= length) {
                    continue;
                }

                if (do_bins) {
                    for (int l = l_start; l < length; l += stride) {
                        if (vijk + values[l] == target) {
                            hits += 1;
                            const int pos = (i + j + k + l) % bin_count;
                            bins[pos] += 1;
                        }
                    }
                    continue;
                }

                const int l_count = (length - l_start + stride - 1) / stride;
                int processed = 0;
                while (processed < l_count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(l_count - processed));
                    const int *base = values + l_start + processed * stride;
                    vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
                    vint32m1_t sum = __riscv_vadd_vx_i32m1(v, vijk, vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sum, target, vl);
                    hits += (int)__riscv_vcpop_m_b32(m, vl);
                    processed += (int)vl;
                }
            }
        }
    }

    return hits;
}
