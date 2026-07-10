/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4929
 * Dataset record id: teacher::codenet_c0f4e8ba71404836_variant_a::grounded_direct_v1
 * sample_id: codenet_c0f4e8ba71404836_variant_a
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
int reduce_bucket_stride(const int *bucket_sizes, const int *data, int bucket_count, int bucket_index, int stride, int cutoff) {
    if (!bucket_sizes || !data || bucket_count <= 0 || bucket_index < 0 || bucket_index >= bucket_count || stride <= 0) {
        return 0;
    }

    int base = 0;
    for (int i = 0; i < bucket_index; ++i) {
        if (bucket_sizes[i] > 0) {
            base += bucket_sizes[i];
        }
    }

    int len = bucket_sizes[bucket_index];
    if (len <= 0) {
        return 0;
    }

    int sum = 0;
    for (int j = 0; j < len; j += stride) {
        int v = data[base + j];
        if (v > cutoff) {
            sum += v - cutoff;
        } else if (v < -cutoff) {
            sum += -cutoff - v;
        } else {
            sum += v;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_bucket_stride(const int *bucket_sizes, const int *data, int bucket_count, int bucket_index, int stride, int cutoff)
{
    if (!bucket_sizes || !data || bucket_count <= 0 || bucket_index < 0 || bucket_index >= bucket_count || stride <= 0) {
        return 0;
    }

    int base = 0;
    for (int i = 0; i < bucket_index; ++i) {
        if (bucket_sizes[i] > 0) {
            base += bucket_sizes[i];
        }
    }

    int len = bucket_sizes[bucket_index];
    if (len <= 0) {
        return 0;
    }

    const int count = (len + stride - 1) / stride;
    const long byte_stride = (long)stride * (long)sizeof(int32_t);
    const int neg_cutoff = -cutoff;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vnegc = __riscv_vmv_v_x_i32m1(neg_cutoff, vlmax);
    vint32m1_t vacc = vzero;

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(data + base + i * stride), byte_stride, vl);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, cutoff, vl);
        const vbool32_t m_lt_raw = __riscv_vmslt_vx_i32m1_b32(vs, neg_cutoff, vl);
        const vbool32_t m_lt = __riscv_vmandn_mm_b32(m_lt_raw, m_gt, vl);

        const vint32m1_t v_gt = __riscv_vsub_vx_i32m1(vs, cutoff, vl);
        const vint32m1_t v_lt = __riscv_vsub_vv_i32m1(vnegc, vs, vl);

        vint32m1_t vres = vs;
        vres = __riscv_vmerge_vvm_i32m1(vres, v_gt, m_gt, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, v_lt, m_lt, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vres, vl);
        i += (int)vl;
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
