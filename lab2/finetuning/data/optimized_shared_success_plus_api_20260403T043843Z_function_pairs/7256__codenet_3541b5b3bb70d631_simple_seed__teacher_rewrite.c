/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7256
 * Dataset record id: teacher::codenet_3541b5b3bb70d631_simple_seed::grounded_direct_v1
 * sample_id: codenet_3541b5b3bb70d631_simple_seed
 * split: test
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
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n)
{
    for (int i = 0; i < n; ++i) {
        long long a = (long long)in[i];
        long double Su = 0.0L, A = (long double)a, B;

        while (a > 0) {
            Su += (long double)(a % 10);
            a /= 10;
        }

        B = A / Su;
        out[i] = (float)B;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat64m2_t vfd = __riscv_vfwcvt_f_f_v_f64m2(vin, vl);

        vint64m2_t va = __riscv_vfcvt_rtz_x_f_v_i64m2(vfd, vl);
        vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vtmp = __riscv_vmax_vv_i64m2(va, vzero, vl);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

        for (;;) {
            vbool32_t m = __riscv_vmsgt_vx_i64m2_b32(vtmp, 0, vl);
            unsigned long active = (unsigned long)__riscv_vcpop_m_b32(m, vl);
            if (active == 0) {
                break;
            }
            vint64m2_t vrem = __riscv_vrem_vx_i64m2(vtmp, 10, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, vrem, vl);
            vtmp = __riscv_vdiv_vx_i64m2(vtmp, 10, vl);
        }

        vfloat64m2_t vA = __riscv_vfcvt_f_x_v_f64m2(va, vl);
        vfloat64m2_t vSu = __riscv_vfcvt_f_x_v_f64m2(vsum, vl);
        vfloat64m2_t vB = __riscv_vfdiv_vv_f64m2(vA, vSu, vl);

        vfloat32m1_t vout = __riscv_vfncvt_f_f_w_f32m1(vB, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
