/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2721
 * Dataset record id: teacher::codenet_64773b3fba8bff1f_simple_seed::grounded_direct_v1
 * sample_id: codenet_64773b3fba8bff1f_simple_seed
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
int f(const int *a, int *b, int n, int k) {
  int c = 0;
  for (int i = 0; i < n; ++i) {
    int v = a[i] + k;
    b[i] = v;
    c += (v > 0);
  }
  return c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int f(const int *a, int *b, int n, int k)
{
    if (n <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    if (vl < 2) {
        int c = 0;
        for (int i = 0; i < n; ++i) {
            int v = a[i] + k;
            b[i] = v;
            c += (v > 0);
        }
        return c;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vcnt = vzero;

    int c_scalar = 0;
    int i = 0;
    const int last_full = n - (int)vl;
    for (; i <= last_full; i += (int)vl) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vv = __riscv_vadd_vx_i32m1(va, (int32_t)k, vl);
        __riscv_vse32_v_i32m1((int32_t *)(b + i), vv, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vv, 0, vl);
        vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vzero, vone, mpos, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, vdelta, vl);
    }

    for (; i < n; ++i) {
        int v = a[i] + k;
        b[i] = v;
        c_scalar += (v > 0);
    }

    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
    int c_vec = __riscv_vmv_x_s_i32m1_i32(vtotal);
    return c_vec + c_scalar;
}
