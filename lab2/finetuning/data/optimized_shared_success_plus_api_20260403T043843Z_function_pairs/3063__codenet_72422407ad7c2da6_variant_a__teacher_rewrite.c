/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3063
 * Dataset record id: teacher::codenet_72422407ad7c2da6_variant_a::grounded_direct_v1
 * sample_id: codenet_72422407ad7c2da6_variant_a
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
long long count_strided_quadruple_matches(const int *data, int length, int stride, int target, int *hit_count) {
    if (data == 0 || hit_count == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        hit_count[i] = 0;
    }

    long long total = 0;
    for (int i = 0; i < length; i += stride) {
        int vi = *(data + i);
        for (int j = i + stride; j < length; j += stride) {
            int vij = vi + *(data + j);
            for (int k = j + stride; k < length; k += stride) {
                int vijk = vij + *(data + k);
                for (int l = k + stride; l < length; l += stride) {
                    if (vijk + *(data + l) == target) {
                        total++;
                        hit_count[i] += 1;
                        hit_count[j] += 1;
                        hit_count[k] += 1;
                        hit_count[l] += 1;
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_quadruple_matches(const int *data, int length, int stride, int target,
                                         int *hit_count)
{
    if (data == 0 || hit_count == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int32_t *hit32 = (int32_t *)hit_count;

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hit32 + i, vzero, vl);
        i += (int)vl;
    }

    long long total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const int32_t *data32 = (const int32_t *)data;

    for (int i = 0; i < length; i += stride) {
        int32_t vi = data32[i];
        for (int j = i + stride; j < length; j += stride) {
            int32_t vij = vi + data32[j];
            for (int k = j + stride; k < length; k += stride) {
                int32_t vijk = vij + data32[k];

                int l_start = k + stride;
                if (l_start >= length) {
                    continue;
                }

                int rem = (length - l_start + stride - 1) / stride;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)rem);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
                vint32m1_t vcount = vzero;

                for (ptrdiff_t off = 0; off < (ptrdiff_t)rem; off += (ptrdiff_t)vlmax) {
                    size_t remaining = (size_t)((ptrdiff_t)rem - off);
                    vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                    ptrdiff_t base_index = (ptrdiff_t)l_start + off * (ptrdiff_t)stride;
                    const int32_t *base_data = data32 + base_index;
                    int32_t *base_hit = hit32 + base_index;

                    vint32m1_t vvals = __riscv_vlse32_v_i32m1_m(m_act, base_data, byte_stride, vlmax);
                    vint32m1_t vsums = __riscv_vadd_vx_i32m1(vvals, vijk, vlmax);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsums, target, vlmax);
                    meq = __riscv_vmand_mm_b32(meq, m_act, vlmax);

                    vcount = __riscv_vadd_vv_i32m1_m(meq, vcount, vone, vlmax);

                    vint32m1_t vhit = __riscv_vlse32_v_i32m1_m(m_act, base_hit, byte_stride, vlmax);
                    vint32m1_t vhit_inc = __riscv_vadd_vx_i32m1(vhit, 1, vlmax);
                    __riscv_vsse32_v_i32m1_m(meq, base_hit, byte_stride, vhit_inc, vlmax);
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
                int32_t matches = 0;
                __riscv_vse32_v_i32m1(&matches, vred, 1);

                if (matches) {
                    total += (long long)matches;
                    hit32[i] += matches;
                    hit32[j] += matches;
                    hit32[k] += matches;
                }
            }
        }
    }

    return total;
}
