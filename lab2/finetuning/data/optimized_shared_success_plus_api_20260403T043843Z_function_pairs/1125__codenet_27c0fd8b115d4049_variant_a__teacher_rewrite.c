/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1125
 * Dataset record id: teacher::codenet_27c0fd8b115d4049_variant_a::grounded_direct_v1
 * sample_id: codenet_27c0fd8b115d4049_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int digit_root_stride_reduce(const int *input, int length, int stride, int threshold, int *marks) {
    int acc = 0;
    int i = 0;
    const int *ptr;

    if (input == 0 || marks == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptr = input;
    while (i < length) {
        unsigned int n;
        unsigned int s = 0;
        int root;

        if (*ptr < 0) {
            n = (unsigned int)(-((long long)*ptr));
        } else {
            n = (unsigned int)(*ptr);
        }

        while (n > 9u) {
            s = 0u;
            while (n != 0u) {
                s += n % 10u;
                n /= 10u;
            }
            n = s;
        }

        root = (int)n;
        if (root >= threshold) {
            marks[i] = root;
            acc += root;
        } else {
            marks[i] = -root;
            acc -= root;
        }

        ptr += stride;
        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_root_stride_reduce(const int *input, int length, int stride, int threshold, int *marks)
{
    if (input == 0 || marks == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int i = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < length) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const vint32m1_t vin = __riscv_vlse32_v_i32m1(
            (const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vin, 0, vl);
        const vint32m1_t vneg = __riscv_vneg_v_i32m1(vin, vl);
        const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vin, vneg, mneg, vl);

        const vuint32m1_t n = __riscv_vreinterpret_v_i32m1_u32m1(vabs);
        const vuint32m1_t q0 = __riscv_vmulhu_vx_u32m1(n, 0x38E38E39u, vl);
        const vuint32m1_t q = __riscv_vsrl_vx_u32m1(q0, 1, vl);
        const vuint32m1_t q8 = __riscv_vsll_vx_u32m1(q, 3, vl);
        const vuint32m1_t q9 = __riscv_vadd_vv_u32m1(q8, q, vl);
        const vuint32m1_t rem = __riscv_vsub_vv_u32m1(n, q9, vl);

        vuint32m1_t root = rem;
        const vbool32_t mrem0 = __riscv_vmseq_vx_u32m1_b32(rem, 0, vl);
        root = __riscv_vmerge_vxm_u32m1(root, 9u, mrem0, vl);
        const vbool32_t mn0 = __riscv_vmseq_vx_u32m1_b32(n, 0, vl);
        root = __riscv_vmerge_vxm_u32m1(root, 0u, mn0, vl);

        const vint32m1_t root_i = __riscv_vreinterpret_v_u32m1_i32m1(root);
        const vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(root_i, threshold, vl);
        const vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);

        vint32m1_t factor = __riscv_vmv_v_x_i32m1(-1, vl);
        factor = __riscv_vmerge_vxm_i32m1(factor, 1, mge, vl);
        const vint32m1_t out = __riscv_vmul_vv_i32m1(root_i, factor, vl);

        __riscv_vse32_v_i32m1((int32_t *)(marks + i), out, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, out, vl);

        i += (int)vl;
    }

    const vint32m1_t red0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, red0, vlmax);
    int32_t acc = 0;
    __riscv_vse32_v_i32m1(&acc, sumv, 1);
    return (int)acc;
}
