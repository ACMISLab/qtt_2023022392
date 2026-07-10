/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1730
 * Dataset record id: teacher::codenet_3df0d09fe7222c79_simple_seed::grounded_direct_v1
 * sample_id: codenet_3df0d09fe7222c79_simple_seed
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
void codenet_simple_seed_fp_v1(const long long *restrict m,
                              const double *restrict sun,
                              double *restrict sun_out,
                              int n,
                              long long power)
{
    for (int i = 0; i < n; ++i) {
        long long x = m[i] - (m[i] % power) + power - 1;
        long long digsumx = 0;
        long long tempx = x;
        while (tempx > 0) {
            digsumx += tempx % 10;
            tempx /= 10;
        }
        double sunx = (double)x / (double)digsumx;
        double s = sun[i];
        sun_out[i] = (s > sunx) ? sunx : s;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const long long *restrict m, const double *restrict sun, double *restrict sun_out, int n, long long power)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vm = __riscv_vle64_v_i64m1((const int64_t *)(m + i), vl);
        vint64m1_t vmod = __riscv_vrem_vx_i64m1(vm, (int64_t)power, vl);
        vint64m1_t vbase = __riscv_vsub_vv_i64m1(vm, vmod, vl);
        vint64m1_t vx = __riscv_vadd_vx_i64m1(vbase, (int64_t)(power - 1), vl);

        vint64m1_t vy = vx;
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);

        for (;;) {
            vbool64_t my = __riscv_vmsgt_vx_i64m1_b64(vy, 0, vl);
            if (__riscv_vcpop_m_b64(my, vl) == 0) {
                break;
            }
            vint64m1_t vr = __riscv_vrem_vx_i64m1(vy, 10, vl);
            vz = __riscv_vadd_vv_i64m1(vz, vr, vl);
            vy = __riscv_vdiv_vx_i64m1(vy, 10, vl);
        }

        vbool64_t mxpos = __riscv_vmsgt_vx_i64m1_b64(vx, 0, vl);
        vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vl);
        vz = __riscv_vmerge_vvm_i64m1(vzero_i, vz, mxpos, vl);

        vfloat64m1_t vxf = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat64m1_t vzf = __riscv_vfcvt_f_x_v_f64m1(vz, vl);
        vfloat64m1_t vsunx = __riscv_vfdiv_vv_f64m1(vxf, vzf, vl);

        vfloat64m1_t vs = __riscv_vle64_v_f64m1(sun + i, vl);
        __riscv_vse64_v_f64m1(sun_out + i, vs, vl);

        vbool64_t mgt = __riscv_vmflt_vv_f64m1_b64(vsunx, vs, vl);
        __riscv_vse64_v_f64m1_m(mgt, sun_out + i, vsunx, vl);

        i += (int)vl;
    }
}
