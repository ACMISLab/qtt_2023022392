/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6930
 * Dataset record id: teacher::codenet_85addc37a387bfb6_variant_a::grounded_direct_v1
 * sample_id: codenet_85addc37a387bfb6_variant_a
 * split: val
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
int stride_conditional_reduce(const int *input, int *output, int n, int stride, int x, int y) {
    if (n <= 0 || stride <= 0) return 0;

    int t = x + y;
    int k = 0;
    while (t != 0) {
        t /= 10;
        k += 1;
    }
    if (k == 0) k = 1;

    int i = 0;
    int sum = 0;
    while (i < n) {
        int idx = i * stride;
        int v = input[idx];
        if ((v & 1) == 0) {
            v += k;
        } else {
            v -= k;
        }
        output[idx] = v;
        sum += v;
        i += 1;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(const int *input, int *output, int n, int stride, int x, int y)
{
    if (n <= 0 || stride <= 0) return 0;

    int t = x + y;
    int k = 0;
    while (t != 0) {
        t /= 10;
        k += 1;
    }
    if (k == 0) k = 1;

    int i = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *pin = (const int32_t *)input + (ptrdiff_t)i * (ptrdiff_t)stride;
        int32_t *pout = (int32_t *)output + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1(pin, byte_stride, vl);
        vint32m1_t parity = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(parity, 0, vl);

        vint32m1_t vplus = __riscv_vadd_vx_i32m1(v, k, vl);
        vint32m1_t vminus = __riscv_vsub_vx_i32m1(v, k, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vminus, vplus, meven, vl);

        __riscv_vsse32_v_i32m1(pout, byte_stride, vout, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
