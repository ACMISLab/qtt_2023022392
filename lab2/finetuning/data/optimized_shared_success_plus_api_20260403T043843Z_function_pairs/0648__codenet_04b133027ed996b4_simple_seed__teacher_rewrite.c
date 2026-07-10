/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0648
 * Dataset record id: teacher::codenet_04b133027ed996b4_simple_seed::grounded_direct_v1
 * sample_id: codenet_04b133027ed996b4_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n) {
    double sqrt(double);

    for (int idx = 0; idx < n; ++idx) {
        int num = (int)in[idx];
        int is_prime;

        if (num == 2) {
            is_prime = 1;
        } else if (num % 2 == 0) {
            is_prime = 0;
        } else {
            is_prime = 1;
            double sqrtNum = sqrt((double)num);
            for (int i = 3; (double)i <= sqrtNum; i += 2) {
                is_prime &= (num % i != 0);
            }
        }

        out[idx] = is_prime ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n) {
    if (n <= 0) return;

    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
        vint32m1_t vnum = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

        vbool32_t m_num2 = __riscv_vmseq_vx_i32m1_b32(vnum, 2, vl);

        vint32m1_t vone_i = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vpar = __riscv_vand_vv_i32m1(vnum, vone_i, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vl);
        vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vl);

        vbool32_t m_prime = __riscv_vmor_mm_b32(m_num2, m_odd, vl);

        vfloat64m2_t vnum_d = __riscv_vfwcvt_f_x_v_f64m2(vnum, vl);
        vfloat64m2_t vsqrt = __riscv_vfsqrt_v_f64m2(vnum_d, vl);

        for (int div = 3;; div += 2) {
            vfloat64m2_t vdiv = __riscv_vfmv_v_f_f64m2((double)div, vl);
            vbool32_t m_le = __riscv_vmfle_vv_f64m2_b32(vdiv, vsqrt, vl);
            vbool32_t m_check = __riscv_vmand_mm_b32(m_odd, m_le, vl);

            if (__riscv_vcpop_m_b32(m_check, vl) == 0) break;

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vnum, div, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);

            vbool32_t m_keep = __riscv_vmor_mm_b32(m_nz, __riscv_vmnot_m_b32(m_check, vl), vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
        }

        vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vone_f = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero_f, vone_f, m_prime, vl);
        __riscv_vse32_v_f32m1(out + idx, vout, vl);

        idx += (int)vl;
    }
}
