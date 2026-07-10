/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0393
 * Dataset record id: teacher::codenet_079f85b1284ecf57_variant_a::grounded_direct_v1
 * sample_id: codenet_079f85b1284ecf57_variant_a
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
int count_stride_quadruple_matches(const int *x, int length, int stride, int target, int *per_index_hits)
{
    int total_hits = 0;
    if (x == 0 || per_index_hits == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        per_index_hits[i] = 0;
    }

    for (int i = 0; i < length; i += stride) {
        for (int j = i + stride; j < length; j += stride) {
            for (int k = j + stride; k < length; k += stride) {
                for (int l = k + stride; l < length; l += stride) {
                    int s = x[i] + x[j] + x[k] + x[l];
                    if (s == target) {
                        ++total_hits;
                        per_index_hits[i] += 1;
                        per_index_hits[j] += 1;
                        per_index_hits[k] += 1;
                        per_index_hits[l] += 1;
                    }
                }
            }
        }
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_quadruple_matches(const int *x, int length, int stride, int target, int *per_index_hits)
{
    int total_hits = 0;
    if (x == 0 || per_index_hits == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(per_index_hits + i, vzero, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < length; i += stride) {
        int xi = x[i];
        for (int j = i + stride; j < length; j += stride) {
            int xij = xi + x[j];
            for (int k = j + stride; k < length; k += stride) {
                int base = xij + x[k];
                int l = k + stride;

                while (l < length) {
                    size_t remaining = (size_t)((length - l + stride - 1) / stride);
                    size_t vl = __riscv_vsetvl_e32m1(remaining);

                    vint32m1_t vx = __riscv_vlse32_v_i32m1(x + l, byte_stride, vl);
                    vint32m1_t vs = __riscv_vadd_vx_i32m1(vx, base, vl);
                    vbool32_t match = __riscv_vmseq_vx_i32m1_b32(vs, target, vl);

                    size_t hits = __riscv_vcpop_m_b32(match, vl);
                    if (hits) {
                        total_hits += (int)hits;
                        per_index_hits[i] += (int)hits;
                        per_index_hits[j] += (int)hits;
                        per_index_hits[k] += (int)hits;
                    }

                    vint32m1_t vcnt = __riscv_vlse32_v_i32m1(per_index_hits + l, byte_stride, vl);
                    vint32m1_t vcnt1 = __riscv_vadd_vx_i32m1(vcnt, 1, vl);
                    vcnt = __riscv_vmerge_vvm_i32m1(vcnt, vcnt1, match, vl);
                    __riscv_vsse32_v_i32m1(per_index_hits + l, byte_stride, vcnt, vl);

                    l += (int)vl * stride;
                }
            }
        }
    }

    return total_hits;
}
