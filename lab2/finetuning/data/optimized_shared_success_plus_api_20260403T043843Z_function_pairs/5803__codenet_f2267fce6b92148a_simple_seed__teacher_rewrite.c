/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5803
 * Dataset record id: teacher::codenet_f2267fce6b92148a_simple_seed::grounded_direct_v1
 * sample_id: codenet_f2267fce6b92148a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int compose_decimal_le(const int *restrict v, int n) {
    int num = 1;
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += v[i] * num;
        num *= 10;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compose_decimal_le(const int *restrict v, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    size_t lanes_needed = (size_t)n < vlmax ? (size_t)n : vlmax;
    int32_t pow10_lane[vlmax];
    int pow10_step = 1;
    for (size_t j = 0; j < lanes_needed; ++j) {
        pow10_lane[j] = (int32_t)pow10_step;
        pow10_step *= 10;
    }
    for (size_t j = lanes_needed; j < vlmax; ++j) {
        pow10_lane[j] = 1;
    }
    vint32m1_t vp10 = __riscv_vle32_v_i32m1(pow10_lane, vlmax);

    int num = 1;
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    if (lanes_needed == vlmax) {
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vlmax);
            vint32m1_t w = __riscv_vmul_vx_i32m1(vp10, num, vlmax);
            vint64m2_t prod = __riscv_vwmul_vv_i64m2(vv, w, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, prod, vlmax);
            num *= pow10_step;
        }
    }

    int rem = n - i;
    if (rem > 0) {
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);
        vint32m1_t vv = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(v + i), vlmax);
        vint32m1_t w = __riscv_vmul_vx_i32m1(vp10, num, vlmax);
        vint64m2_t prod = __riscv_vwmul_vv_i64m2(vv, w, vlmax);
        vacc = __riscv_vadd_vv_i64m2_m(m, vacc, prod, vlmax);
    }

    vint64m1_t vs0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vs0, vlmax);
    long long sum = __riscv_vmv_x_s_i64m1_i64(vres);
    return (int)sum;
}
