/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3458
 * Dataset record id: teacher::codenet_835f27005536e521_variant_a::grounded_direct_v1
 * sample_id: codenet_835f27005536e521_variant_a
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
int reduce_strided_prefix(const int *tree, int length, int index, int stride, int cutoff) {
    if (!tree || length <= 0 || index <= 0 || stride <= 0) return 0;

    int sum = 0;
    while (index > 0) {
        int pos = index * stride - 1;
        if (pos >= 0 && pos < length) {
            int value = *(tree + pos);
            if (value > cutoff) {
                sum += value - cutoff;
            } else if (value < -cutoff) {
                sum += value + cutoff;
            } else {
                sum += value;
            }
        }
        index -= index & (-index);
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_prefix(const int *tree, int length, int index, int stride, int cutoff)
{
    if (!tree || length <= 0 || index <= 0 || stride <= 0)
        return 0;

    int gathered[32];
    int count = 0;
    for (int t = index; t > 0; t -= t & -t) {
        int pos = t * stride - 1;
        if ((unsigned)pos < (unsigned)length)
            gathered[count++] = tree[pos];
    }

    if (count == 0)
        return 0;

    int neg_cutoff = -cutoff;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(gathered + i, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, cutoff, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, neg_cutoff, vl);

        vint32m1_t v_hi = __riscv_vsub_vx_i32m1(v, cutoff, vl);
        vint32m1_t v_lo = __riscv_vadd_vx_i32m1(v, cutoff, vl);

        vint32m1_t v_out = v;
        v_out = __riscv_vmerge_vvm_i32m1(v_out, v_lo, m_lt, vl);
        v_out = __riscv_vmerge_vvm_i32m1(v_out, v_hi, m_gt, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, v_out, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(v_sum);
}
