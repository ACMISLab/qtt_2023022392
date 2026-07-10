/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3176
 * Dataset record id: teacher::codenet_7880b7a398576fcc_variant_a::grounded_direct_v1
 * sample_id: codenet_7880b7a398576fcc_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int stride_conditional_reduce(const int *input, int *output, int n, int stride, int cutoff)
{
    int i;
    int total = 0;
    if (stride < 1) {
        stride = 1;
    }
    for (i = 0; i < n; i += stride) {
        int v = input[i];
        if ((v & 1) == 0) {
            output[i] = v + cutoff;
            total += output[i];
        } else {
            output[i] = v - cutoff;
            if (output[i] < 0) {
                output[i] = 0;
            }
            total -= output[i];
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(const int *input, int *output, int n, int stride, int cutoff)
{
    if (stride < 1) {
        stride = 1;
    }
    if (n <= 0) {
        return 0;
    }

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    if (vlmax == 0) {
        int total = 0;
        for (int i = 0; i < n; i += stride) {
            int v = input[i];
            if ((v & 1) == 0) {
                output[i] = v + cutoff;
                total += output[i];
            } else {
                output[i] = v - cutoff;
                if (output[i] < 0) {
                    output[i] = 0;
                }
                total -= output[i];
            }
        }
        return total;
    }

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const ptrdiff_t base = (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vin = __riscv_vlse32_v_i32m1((const int32_t *)(input + base), byte_stride, vl);

        vuint32m1_t vpar = __riscv_vand_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vin), 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

        vint32m1_t veven = __riscv_vadd_vx_i32m1(vin, cutoff, vl);
        vint32m1_t vodd = __riscv_vsub_vx_i32m1(vin, cutoff, vl);
        vodd = __riscv_vmax_vx_i32m1(vodd, 0, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vodd, veven, m_even, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(output + base), byte_stride, vout, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vout, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vout, m_even, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
