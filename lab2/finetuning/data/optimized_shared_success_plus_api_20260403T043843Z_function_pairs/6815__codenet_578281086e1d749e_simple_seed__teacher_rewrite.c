/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6815
 * Dataset record id: teacher::codenet_578281086e1d749e_simple_seed::grounded_direct_v1
 * sample_id: codenet_578281086e1d749e_simple_seed
 * split: val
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
void cal(const long long *restrict nums, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        long long num = nums[i];
        long long tmp = num;
        double dig = 0.0;
        while (tmp) {
            dig += (double)(tmp % 10);
            tmp /= 10;
        }
        out[i] = (double)num / dig;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cal(const long long *restrict nums, double *restrict out, int n)
{
    if (n <= 0) return;

    const long *nums_long = (const long *)(const void *)nums;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vnum_i = __riscv_vle64_v_i64m1(nums_long + i, vl);
        vint64m1_t vtmp = vnum_i;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        for (;;) {
            vbool64_t m = __riscv_vmsne_vx_i64m1_b64(vtmp, 0, vl);
            if (__riscv_vcpop_m_b64(m, vl) == 0) {
                break;
            }
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vtmp, 10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vrem, vl);
            vtmp = __riscv_vdiv_vx_i64m1(vtmp, 10, vl);
        }

        vfloat64m1_t vnum = __riscv_vfcvt_f_x_v_f64m1(vnum_i, vl);
        vfloat64m1_t vdig = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vnum, vdig, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (int)vl;
    }
}
