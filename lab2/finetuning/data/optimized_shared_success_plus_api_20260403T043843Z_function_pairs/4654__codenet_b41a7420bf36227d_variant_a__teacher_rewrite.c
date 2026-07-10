/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4654
 * Dataset record id: teacher::codenet_b41a7420bf36227d_variant_a::grounded_direct_v1
 * sample_id: codenet_b41a7420bf36227d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long stride_factorial_reduce(const int *x, int n, int stride, int threshold, int *tag)
{
    if (x == 0 || tag == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long sum = 0;
    int gate = threshold < 0 ? 0 : threshold;

    for (int i = 0; i < n; ++i) {
        const int *p = x + i;
        int current = *p;
        int prev = (i >= stride) ? *(p - stride) : current;
        int delta = current - prev;
        int mag = delta < 0 ? -delta : delta;
        int remainder = mag % 8;

        int factorial = 1;
        for (int k = 2; k <= remainder; ++k) {
            factorial *= k;
        }

        int score = (delta >= 0) ? factorial : -factorial;
        if (mag >= gate) {
            tag[i] = 1;
            sum += score;
        } else {
            tag[i] = 0;
            sum += delta;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_factorial_reduce(const int *x, int n, int stride, int threshold, int *tag)
{
    if (x == 0 || tag == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long sum = 0;
    const int gate = (threshold < 0) ? 0 : threshold;

    const int pre = (stride < n) ? stride : n;
    if (gate == 0) {
        for (int i = 0; i < pre; ++i) {
            tag[i] = 1;
        }
        sum += (long long)pre;
    } else {
        for (int i = 0; i < pre; ++i) {
            tag[i] = 0;
        }
    }

    if (pre >= n) {
        return sum;
    }

    const int factorial_table[8] = {1, 1, 2, 6, 24, 120, 720, 5040};

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = pre;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        const vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(x + i - stride), vl);
        const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vcur, vprev, vl);

        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
        const vint32m1_t vnegd = __riscv_vneg_v_i32m1(vdelta, vl);
        const vint32m1_t vmag = __riscv_vmerge_vvm_i32m1(vdelta, vnegd, mneg, vl);

        const vuint32m1_t vmag_u = __riscv_vreinterpret_v_i32m1_u32m1(vmag);
        const vuint32m1_t vrem = __riscv_vand_vx_u32m1(vmag_u, 7u, vl);
        const vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(vrem, 2, vl);
        const vint32m1_t vfact = __riscv_vloxei32_v_i32m1((const int32_t *)factorial_table, vbytes, vl);

        const vint32m1_t vnegfact = __riscv_vneg_v_i32m1(vfact, vl);
        const vint32m1_t vscore = __riscv_vmerge_vvm_i32m1(vfact, vnegfact, mneg, vl);

        const vbool32_t mgate = __riscv_vmsge_vx_i32m1_b32(vmag, gate, vl);

        vint32m1_t vtag = __riscv_vmv_v_x_i32m1(0, vl);
        vtag = __riscv_vadd_vx_i32m1_m(mgate, vtag, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(tag + i), vtag, vl);

        const vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vdelta, vscore, mgate, vl);
        const vint64m2_t vcontrib64 = __riscv_vwadd_vx_i64m2(vcontrib, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    sum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    return sum;
}
