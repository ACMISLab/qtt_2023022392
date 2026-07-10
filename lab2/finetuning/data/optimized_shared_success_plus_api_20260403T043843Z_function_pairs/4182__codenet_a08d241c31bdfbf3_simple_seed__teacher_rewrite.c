/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4182
 * Dataset record id: teacher::codenet_a08d241c31bdfbf3_simple_seed::grounded_direct_v1
 * sample_id: codenet_a08d241c31bdfbf3_simple_seed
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
void e(int *p, int n) {
  for (int i = 0; i < n; ++i) {
    int v = p[i];
    p[i] = (v != 0) & (i > 1);
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void e(int *p, int n)
{
    if (n <= 0)
        return;

    size_t nsz = (size_t)n;
    p[0] = 0;
    if (nsz > 1)
        p[1] = 0;

    int32_t *base = (int32_t *)p;
    for (size_t i = 2; i < nsz; ) {
        size_t vl = __riscv_vsetvl_e32m1(nsz - i);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + i), vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(zeros, 1, nz, vl);
        __riscv_vse32_v_i32m1(base + i, out, vl);
        i += vl;
    }
}
