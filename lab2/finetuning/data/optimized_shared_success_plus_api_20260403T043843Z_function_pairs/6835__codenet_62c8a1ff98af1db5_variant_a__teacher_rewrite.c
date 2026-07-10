/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6835
 * Dataset record id: teacher::codenet_62c8a1ff98af1db5_variant_a::grounded_direct_v1
 * sample_id: codenet_62c8a1ff98af1db5_variant_a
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
int stride_prime_reduction(const int *input, int n, int stride, unsigned char *prime_flags, int *prefix_score) {
    if (!input || !prime_flags || !prefix_score || n <= 0 || stride <= 0) {
        return 0;
    }

    int prime_count = 0;
    int rolling = 0;
    const int *p = input;

    for (int i = 0; i < n; ++i, p += stride) {
        int x = *p;
        int is_prime = (x >= 2);

        if (is_prime && x % 2 == 0) {
            is_prime = (x == 2);
        }

        if (is_prime && x > 2) {
            for (int d = 3; (long long)d * d <= (long long)x; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        prime_flags[i] = (unsigned char)is_prime;

        if (is_prime) {
            rolling += x;
            prime_count++;
        } else {
            rolling -= (x >= 0) ? (x & 7) : ((-x) & 7);
        }

        prefix_score[i] = rolling;
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_reduction(const int *input, int n, int stride, unsigned char *prime_flags, int *prefix_score)
{
    if (!input || !prime_flags || !prefix_score || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        const int *p = input + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m4_t vx = __riscv_vlse32_v_i32m4((const int32_t *)p, byte_stride, vl);

        vbool8_t prime = __riscv_vmsge_vx_i32m4_b8(vx, 2, vl);
        vint32m4_t vx_and1 = __riscv_vand_vx_i32m4(vx, 1, vl);
        vbool8_t even = __riscv_vmseq_vx_i32m4_b8(vx_and1, 0, vl);
        vbool8_t is2 = __riscv_vmseq_vx_i32m4_b8(vx, 2, vl);
        vbool8_t odd = __riscv_vmnot_m_b8(even, vl);
        vbool8_t keep = __riscv_vmor_mm_b8(odd, is2, vl);
        prime = __riscv_vmand_mm_b8(prime, keep, vl);

        vbool8_t gt2 = __riscv_vmsgt_vx_i32m4_b8(vx, 2, vl);
        vbool8_t cand = __riscv_vmand_mm_b8(prime, gt2, vl);

        for (int d = 3; ; d += 2) {
            long long dd64 = (long long)d * (long long)d;
            if (dd64 > 2147483647LL) {
                break;
            }
            int dd = (int)dd64;

            vbool8_t ge_dd = __riscv_vmsge_vx_i32m4_b8(vx, dd, vl);
            vbool8_t active = __riscv_vmand_mm_b8(cand, ge_dd, vl);
            if (__riscv_vcpop_m_b8(active, vl) == 0) {
                break;
            }

            vint32m4_t vrem = __riscv_vrem_vx_i32m4(vx, d, vl);
            vbool8_t div0 = __riscv_vmseq_vx_i32m4_b8(vrem, 0, vl);
            vbool8_t div0_active = __riscv_vmand_mm_b8(div0, active, vl);
            prime = __riscv_vmandn_mm_b8(prime, div0_active, vl);
            cand = __riscv_vmandn_mm_b8(cand, div0_active, vl);
        }

        size_t vl8 = __riscv_vsetvl_e8m1(vl);
        vuint8m1_t v0 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl8);
        vuint8m1_t vpf = __riscv_vmerge_vxm_u8m1(v0, (uint8_t)1, prime, vl8);
        __riscv_vse8_v_u8m1((uint8_t *)(prime_flags + i), vpf, vl8);

        i += (int)vl;
    }

    int prime_count = 0;
    int rolling = 0;
    const int *p = input;
    for (int i = 0; i < n; ++i, p += stride) {
        int x = *p;
        int is_prime = (int)prime_flags[i];

        if (is_prime) {
            rolling += x;
            prime_count++;
        } else {
            rolling -= (x >= 0) ? (x & 7) : ((-x) & 7);
        }

        prefix_score[i] = rolling;
    }

    return prime_count;
}
