/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4092
 * Dataset record id: teacher::codenet_9d47a324dacbd54e_variant_a::grounded_direct_v1
 * sample_id: codenet_9d47a324dacbd54e_variant_a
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
int scan_stride_primes(const int *src, int n, int stride, unsigned char *tag, long long *prime_sum) {
    int i, d, prime_count = 0;
    long long acc = 0;

    if (src == 0 || tag == 0 || n <= 0) {
        if (prime_sum != 0) {
            *prime_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        tag[i] = 0;
    }

    for (i = 0; i < n; i += stride) {
        int v = *(src + i);
        int is_prime = 1;

        if (v < 2) {
            is_prime = 0;
        } else if ((v & 1) == 0) {
            is_prime = (v == 2);
        } else {
            for (d = 3; (long long)d * (long long)d <= (long long)v; d += 2) {
                if (v % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            tag[i] = 1;
            acc += v;
            prime_count++;
        } else if (v > 2 && (v % 3 == 0)) {
            tag[i] = 2;
            acc -= v;
        }
    }

    if (prime_sum != 0) {
        *prime_sum = acc;
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_stride_primes(const int *src, int n, int stride, unsigned char *tag, long long *prime_sum)
{
    if (src == 0 || tag == 0 || n <= 0) {
        if (prime_sum != 0) {
            *prime_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(tag + i), z, vl);
        i += (int)vl;
    }

    int active_count = (n + stride - 1) / stride;

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vacc_sum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_cnt = __riscv_vmv_v_x_i64m2(0, vlmax);

    long src_bstride = (long)stride * (long)sizeof(int32_t);
    long tag_bstride = (long)stride;

    int processed = 0;
    while (processed < active_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(active_count - processed));
        size_t base_index = (size_t)processed * (size_t)stride;

        vint32m1_t vx =
            __riscv_vlse32_v_i32m1((const int32_t *)(src + base_index), src_bstride, vl);

        vbool32_t mask_v2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t mask_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t mask_odd = __riscv_vmnot_m_b32(mask_even, vl);

        vbool32_t mask_lt3 = __riscv_vmslt_vx_i32m1_b32(vx, 3, vl);
        vbool32_t mask_ge3 = __riscv_vmnot_m_b32(mask_lt3, vl);

        vbool32_t mask_prime = __riscv_vmand_mm_b32(mask_odd, mask_ge3, vl);

        for (int d = 3; d <= 46340; d += 2) {
            int d2 = d * d;
            vbool32_t mask_ge_d2 =
                __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vx, d2, vl), vl);
            vbool32_t mask_test = __riscv_vmand_mm_b32(mask_prime, mask_ge_d2, vl);
            if (__riscv_vcpop_m_b32(mask_test, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t mask_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t mask_comp = __riscv_vmand_mm_b32(mask_test, mask_div, vl);
            mask_prime =
                __riscv_vmand_mm_b32(mask_prime, __riscv_vmnot_m_b32(mask_comp, vl), vl);
        }

        vbool32_t mask_prime_final = __riscv_vmor_mm_b32(mask_prime, mask_v2, vl);

        vint32m1_t rem3 = __riscv_vrem_vx_i32m1(vx, 3, vl);
        vbool32_t mask_div3 = __riscv_vmseq_vx_i32m1_b32(rem3, 0, vl);
        vbool32_t mask_m3 = __riscv_vmand_mm_b32(mask_ge3, mask_div3, vl);
        mask_m3 =
            __riscv_vmand_mm_b32(mask_m3, __riscv_vmnot_m_b32(mask_prime_final, vl), vl);

        size_t vltag = __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vtag = __riscv_vmv_v_x_u8mf4(0, vltag);
        vuint8mf4_t v1 = __riscv_vmv_v_x_u8mf4(1, vltag);
        vuint8mf4_t v2u = __riscv_vmv_v_x_u8mf4(2, vltag);
        vtag = __riscv_vmerge_vvm_u8mf4(vtag, v2u, mask_m3, vltag);
        vtag = __riscv_vmerge_vvm_u8mf4(vtag, v1, mask_prime_final, vltag);
        __riscv_vsse8_v_u8mf4((uint8_t *)(tag + base_index), tag_bstride, vtag, vltag);

        size_t vl64 = __riscv_vsetvl_e64m2(vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vx, vl64);
        vint64m2_t vneg64 = __riscv_vneg_v_i64m2(v64, vl64);

        vint64m2_t vcontrib = __riscv_vmv_v_x_i64m2(0, vl64);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vneg64, mask_m3, vl64);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, v64, mask_prime_final, vl64);
        vacc_sum = __riscv_vadd_vv_i64m2(vacc_sum, vcontrib, vl64);

        vint64m2_t vone = __riscv_vmv_v_x_i64m2(1, vl64);
        vint64m2_t vcnt = __riscv_vmv_v_x_i64m2(0, vl64);
        vcnt = __riscv_vmerge_vvm_i64m2(vcnt, vone, mask_prime_final, vl64);
        vacc_cnt = __riscv_vadd_vv_i64m2(vacc_cnt, vcnt, vl64);

        processed += (int)vl;
    }

    __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);

    vlmax = __riscv_vsetvlmax_e64m2();
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc_sum, vzero, vlmax);
    vint64m1_t vcntsum = __riscv_vredsum_vs_i64m2_i64m1(vacc_cnt, vzero, vlmax);

    __riscv_vsetvl_e64m1(1);
    int64_t sum;
    int64_t cnt;
    __riscv_vse64_v_i64m1(&sum, vsum, 1);
    __riscv_vse64_v_i64m1(&cnt, vcntsum, 1);

    if (prime_sum != 0) {
        *prime_sum = (long long)sum;
    }
    return (int)cnt;
}
