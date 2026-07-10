/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4594
 * Dataset record id: teacher::codenet_b1a8afc7f7ad7e78_simple_seed::grounded_direct_v1
 * sample_id: codenet_b1a8afc7f7ad7e78_simple_seed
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
void simple_seed(const float *restrict in, float *restrict out, int n) {
    for (int idx = 0; idx < n; ++idx) {
        int Specimen = (int)in[idx];
        double DividedSqrt = __builtin_sqrt((double)Specimen);

        int is_prime = 1;
        for (int i = 2; (double)i <= DividedSqrt; ++i) {
            int divisible = (Specimen % i) == 0;
            is_prime &= (!divisible) | (Specimen == 2);
        }

        out[idx] = is_prime ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const float *restrict in, float *restrict out, int n)
{
    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
        vint32m1_t vspec = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

        vbool32_t prime = __riscv_vmseq_vv_i32m1_b32(vspec, vspec, vl);

        vbool32_t gt2 = __riscv_vmsgt_vx_i32m1_b32(vspec, 2, vl);
        vint32m1_t lsb = __riscv_vand_vx_i32m1(vspec, 1, vl);
        vbool32_t even = __riscv_vmseq_vx_i32m1_b32(lsb, 0, vl);
        vbool32_t comp_even = __riscv_vmand_mm_b32(gt2, even, vl);
        prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(comp_even, vl), vl);

        for (int d = 3; d <= 46340; d += 2) {
            int32_t dd = d * d;
            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vspec, dd, vl);
            vbool32_t ge = __riscv_vmnot_m_b32(lt, vl);
            vbool32_t active = __riscv_vmand_mm_b32(prime, ge, vl);
            if (__riscv_vfirst_m_b32(active, vl) < 0) {
                break;
            }

            vint32m1_t rem = __riscv_vrem_vx_i32m1_m(active, vspec, d, vl);
            vbool32_t div = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            div = __riscv_vmand_mm_b32(active, div, vl);
            prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(div, vl), vl);
        }

        vint32m1_t out_i = __riscv_vmv_v_x_i32m1(0, vl);
        out_i = __riscv_vadd_vx_i32m1_m(prime, out_i, 1, vl);
        vfloat32m1_t out_f = __riscv_vfcvt_f_x_v_f32m1(out_i, vl);
        __riscv_vse32_v_f32m1(out + idx, out_f, vl);

        idx += (int)vl;
    }
}
