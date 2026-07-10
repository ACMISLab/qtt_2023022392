/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4449
 * Dataset record id: teacher::codenet_abccc0844b65f792_simple_seed::grounded_direct_v1
 * sample_id: codenet_abccc0844b65f792_simple_seed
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
void simple_seed_digit_count_fp(const float *restrict x, float *restrict out, int n) {
  int i = 0;
  while (i < n) {
    int a = (int)x[i];
    int ans = 1;
    double p = 9.9999999;

    int c;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;
    c = (p < (double)a); ans += c; p *= c ? 10.0 : 1.0;

    out[i] = (float)ans;
    i++;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_digit_count_fp(const float *restrict x, float *restrict out, int n)
{
  for (int i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vint32m1_t va = __riscv_vfcvt_rtz_x_f_v_i32m1(vx, vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vans = vone;

    vbool32_t m10 = __riscv_vmsge_vx_i32m1_b32(va, 10, vl);
    vbool32_t m100 = __riscv_vmsge_vx_i32m1_b32(va, 100, vl);
    vbool32_t m1000 = __riscv_vmsge_vx_i32m1_b32(va, 1000, vl);
    vbool32_t m10000 = __riscv_vmsge_vx_i32m1_b32(va, 10000, vl);
    vbool32_t m100000 = __riscv_vmsge_vx_i32m1_b32(va, 100000, vl);
    vbool32_t m1000000 = __riscv_vmsge_vx_i32m1_b32(va, 1000000, vl);
    vbool32_t m10000000 = __riscv_vmsge_vx_i32m1_b32(va, 10000000, vl);
    vbool32_t m100000000 = __riscv_vmsge_vx_i32m1_b32(va, 100000000, vl);
    vbool32_t m1000000000 = __riscv_vmsge_vx_i32m1_b32(va, 1000000000, vl);

    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m10, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m100, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m1000, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m10000, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m100000, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m1000000, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m10000000, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m100000000, vl), vl);
    vans = __riscv_vadd_vv_i32m1(vans, __riscv_vmerge_vvm_i32m1(vzero, vone, m1000000000, vl), vl);

    vfloat32m1_t vy = __riscv_vfcvt_f_x_v_f32m1(vans, vl);
    __riscv_vse32_v_f32m1(out + i, vy, vl);

    i += (int)vl;
  }
}
