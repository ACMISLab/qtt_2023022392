/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3296
 * Dataset record id: teacher::codenet_7d46c8558329952b_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d46c8558329952b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void count_digit_array(const int *nums, int *out, int n) {
  int i = 0;
  while (i < n) {
    int x = nums[i];
    int c = (x == 0);
    c += (x > 0);
    c += (x >= 10);
    c += (x >= 100);
    c += (x >= 1000);
    c += (x >= 10000);
    c += (x >= 100000);
    c += (x >= 1000000);
    c += (x >= 10000000);
    c += (x >= 100000000);
    c += (x >= 1000000000);
    out[i] = c;
    i++;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_digit_array(const int *nums, int *out, int n)
{
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
    vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(nums + i), vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vc = vzero;

    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 0, vl), vl), vl);

    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 10, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 100, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 1000, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 10000, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 100000, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 1000000, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 10000000, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 100000000, vl), vl), vl);
    vc = __riscv_vadd_vv_i32m1(vc, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(vx, 1000000000, vl), vl), vl);

    __riscv_vse32_v_i32m1((int32_t *)(out + i), vc, vl);
    i += (int)vl;
  }
}
