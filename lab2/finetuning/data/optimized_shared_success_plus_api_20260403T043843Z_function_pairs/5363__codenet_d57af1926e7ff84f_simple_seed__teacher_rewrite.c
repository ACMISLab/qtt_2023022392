/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5363
 * Dataset record id: teacher::codenet_d57af1926e7ff84f_simple_seed::grounded_direct_v1
 * sample_id: codenet_d57af1926e7ff84f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void rvv_seed_prime_mask_fp(const double *restrict in, float *restrict out, int len) {
    extern double sqrt(double);

    for (int idx = 0; idx < len; ++idx) {
        long long n = (long long)in[idx];
        int is_prime = 1;

        if (n == 1) is_prime = 0;
        if (n != 1 && n != 2) {
            double sq = sqrt((double)n);
            for (long long i = 2; (double)i <= sq; ++i) {
                is_prime &= (n % i != 0);
            }
        }

        out[idx] = is_prime ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_prime_mask_fp(const double *restrict in, float *restrict out, int len)
{
    for (int idx = 0; idx < len; ) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(len - idx));

        vfloat64m2_t vin = __riscv_vle64_v_f64m2(in + idx, vl);
        vint64m2_t n = __riscv_vfcvt_rtz_x_f_v_i64m2(vin, vl);

        vbool32_t eq1 = __riscv_vmseq_vx_i64m2_b32(n, 1, vl);
        vbool32_t eq2 = __riscv_vmseq_vx_i64m2_b32(n, 2, vl);

        vbool32_t prime = __riscv_vmnot_m_b32(eq1, vl);
        vbool32_t do_loop = __riscv_vmnot_m_b32(__riscv_vmor_mm_b32(eq1, eq2, vl), vl);

        vfloat64m2_t dn = __riscv_vfcvt_f_x_v_f64m2(n, vl);
        vfloat64m2_t sq = __riscv_vfsqrt_v_f64m2(dn, vl);

        for (long long i = 2;; ++i) {
            vbool32_t m_le = __riscv_vmfge_vf_f64m2_b32(sq, (double)i, vl);
            vbool32_t active = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(do_loop, prime, vl), m_le, vl);

            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                break;
            }

            vint64m2_t rem = __riscv_vrem_vx_i64m2(n, (int64_t)i, vl);
            vbool32_t div0 = __riscv_vmseq_vx_i64m2_b32(rem, 0, vl);
            vbool32_t composite = __riscv_vmand_mm_b32(active, div0, vl);
            prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(composite, vl), vl);
        }

        size_t vl32 = __riscv_vsetvl_e32m1(vl);
        vint32m1_t out_i = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl32), 1, prime, vl32);
        vfloat32m1_t out_f = __riscv_vfcvt_f_x_v_f32m1(out_i, vl32);
        __riscv_vse32_v_f32m1(out + idx, out_f, vl32);
        idx += (int)vl;
    }
}
