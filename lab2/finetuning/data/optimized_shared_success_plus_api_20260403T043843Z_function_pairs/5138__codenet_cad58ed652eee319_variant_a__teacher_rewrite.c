/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5138
 * Dataset record id: teacher::codenet_cad58ed652eee319_variant_a::grounded_direct_v1
 * sample_id: codenet_cad58ed652eee319_variant_a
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
long long prime_masked_strided_sum(int n, int *is_prime, const int *data, int stride, int threshold, int *qualified_count) {
    if (qualified_count != 0) {
        *qualified_count = 0;
    }
    if (n < 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) {
        is_prime[0] = 0;
    }
    if (n >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= n; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    long long total = 0;
    int count = 0;
    for (int i = 2; i <= n; ++i) {
        int v = *(data + i * stride);
        if (is_prime[i]) {
            if (v >= threshold) {
                total += v;
                count += 1;
            } else {
                total += v / 2;
            }
        } else if ((v & 1) == 0) {
            total -= v;
        }
    }

    if (qualified_count != 0) {
        *qualified_count = count;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prime_masked_strided_sum(int n, int *is_prime, const int *data, int stride, int threshold,
                                  int *qualified_count)
{
    if (qualified_count != 0) {
        *qualified_count = 0;
    }
    if (n < 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (n >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= n; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    if (n < 2) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t remaining = (size_t)(n - 1);
    size_t vl = __riscv_vsetvl_e32m1(remaining);
    size_t vlmax = vl;

    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 2;
    while (i <= n) {
        vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));

        vint32m1_t vprime = __riscv_vle32_v_i32m1((const int32_t *)(is_prime + i), vl);
        vint32m1_t vdata = __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride),
                                                  byte_stride, vl);

        vbool32_t mask_prime = __riscv_vmsne_vx_i32m1_b32(vprime, 0, vl);
        vbool32_t mask_ge = __riscv_vmsge_vx_i32m1_b32(vdata, threshold, vl);

        vint32m1_t vshift = __riscv_vsra_vx_i32m1(vdata, 1, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vdata, 1, vl);
        vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(vdata, 0, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcorr = __riscv_vmerge_vvm_i32m1(vzero32, vlsb, mask_neg, vl);
        vint32m1_t vdiv2 = __riscv_vadd_vv_i32m1(vshift, vcorr, vl);

        vint32m1_t vprime_contrib32 = __riscv_vmerge_vvm_i32m1(vdiv2, vdata, mask_ge, vl);
        vint64m2_t vprime_contrib64 = __riscv_vwadd_vx_i64m2(vprime_contrib32, 0, vl);

        vbool32_t mask_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        vint64m2_t vdata64 = __riscv_vwadd_vx_i64m2(vdata, 0, vl);
        vint64m2_t vneg64 = __riscv_vneg_v_i64m2(vdata64, vl);
        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vnonprime_contrib64 = __riscv_vmerge_vvm_i64m2(vzero64, vneg64, mask_even, vl);

        vint64m2_t vcontrib64 = __riscv_vmerge_vvm_i64m2(vnonprime_contrib64, vprime_contrib64, mask_prime, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vcontrib64, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vge1 = __riscv_vmerge_vvm_i32m1(vzero32, vone, mask_ge, vl);
        vint32m1_t vqual1 = __riscv_vmerge_vvm_i32m1(vzero32, vge1, mask_prime, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, vqual1, vl);

        i += (int)vl;
    }

    vint64m1_t vsum0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vsum0, vlmax);
    long long total = 0;
    __riscv_vse64_v_i64m1((int64_t *)&total, vsum_red, 1);

    vint32m1_t vcnt0 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vcnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vcnt0, vlmax);
    int count = 0;
    __riscv_vse32_v_i32m1((int32_t *)&count, vcnt_red, 1);

    if (qualified_count != 0) {
        *qualified_count = count;
    }
    return total;
}
