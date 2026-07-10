/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2344
 * Dataset record id: teacher::codenet_553de4331bc70b84_variant_a::grounded_direct_v1
 * sample_id: codenet_553de4331bc70b84_variant_a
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
int count_strided_quadruples(const int *values, int length, int target, int stride, int *hit_accum)
{
    if (values == 0 || hit_accum == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        hit_accum[i] = 0;
    }

    int total_hits = 0;
    for (int i = 0; i < length; i += stride) {
        int vi = *(values + i);
        for (int j = i + stride; j < length; j += stride) {
            int vij = vi + *(values + j);
            for (int k = j + stride; k < length; k += stride) {
                int vijk = vij + *(values + k);
                for (int l = k + stride; l < length; l += stride) {
                    int sum = vijk + *(values + l);
                    if (sum == target) {
                        total_hits++;
                        hit_accum[i] += 1;
                        hit_accum[j] += 1;
                        hit_accum[k] += 1;
                        hit_accum[l] += 1;
                    } else if (sum < target) {
                        hit_accum[l] -= 1;
                    }
                }
            }
        }
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruples(const int *values, int length, int target, int stride, int *hit_accum)
{
    if (values == 0 || hit_accum == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0; idx < length;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(length - idx));
        vint32m8_t zeros = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(hit_accum + idx), zeros, vl);
        idx += (int)vl;
    }

    int total_hits = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < length; i += stride) {
        int vi = values[i];
        for (int j = i + stride; j < length; j += stride) {
            int vij = vi + values[j];
            for (int k = j + stride; k < length; k += stride) {
                int vijk = vij + values[k];
                int l_start = k + stride;
                if (l_start >= length) {
                    continue;
                }

                int count = ((length - 1) - l_start) / stride + 1;
                size_t vl_acc = __riscv_vsetvl_e32m4((size_t)count);
                vuint32m4_t hit_vec = __riscv_vmv_v_x_u32m4(0, vl_acc);

                for (int t = 0; t < count;) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(count - t));
                    const int32_t *base = (const int32_t *)(values + l_start + t * stride);
                    vint32m4_t vlv = __riscv_vlse32_v_i32m4(base, byte_stride, vl);
                    vint32m4_t vsum = __riscv_vadd_vx_i32m4(vlv, vijk, vl);

                    vbool8_t m_eq = __riscv_vmseq_vx_i32m4_b8(vsum, target, vl);
                    vbool8_t m_lt = __riscv_vmslt_vx_i32m4_b8(vsum, target, vl);

                    int32_t *hbase = (int32_t *)(hit_accum + l_start + t * stride);
                    vint32m4_t vacc = __riscv_vlse32_v_i32m4(hbase, byte_stride, vl);
                    vint32m4_t delta = __riscv_vmv_v_x_i32m4(0, vl);
                    delta = __riscv_vmerge_vxm_i32m4(delta, 1, m_eq, vl);
                    delta = __riscv_vmerge_vxm_i32m4(delta, -1, m_lt, vl);
                    vacc = __riscv_vadd_vv_i32m4(vacc, delta, vl);
                    __riscv_vsse32_v_i32m4(hbase, byte_stride, vacc, vl);

                    vuint32m4_t inc = __riscv_vmv_v_x_u32m4(0, vl);
                    inc = __riscv_vmerge_vxm_u32m4(inc, 1, m_eq, vl);
                    hit_vec = __riscv_vadd_vv_u32m4(hit_vec, inc, vl);

                    t += (int)vl;
                }

                vuint32m1_t hit_sum =
                    __riscv_vredsum_vs_u32m4_u32m1(hit_vec, __riscv_vmv_v_x_u32m1(0, 1), vl_acc);
                int hits = (int)__riscv_vmv_x_s_u32m1_u32(hit_sum);
                total_hits += hits;
                hit_accum[i] += hits;
                hit_accum[j] += hits;
                hit_accum[k] += hits;
            }
        }
    }

    return total_hits;
}
