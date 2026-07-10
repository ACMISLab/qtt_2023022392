/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4807
 * Dataset record id: teacher::codenet_bb721cf73a139dba_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb721cf73a139dba_simple_seed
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
int solve(const int *a, int n) {
    int m = -1;
    for (int i = 0; i < n; ++i) {
        int newValue = a[i] + i;
        if (m == -1 || newValue < m) m = newValue;
    }
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *a, int n)
{
    if (n <= 0) return -1;

    const int32_t init = (int32_t)0x7fffffff;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(init, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vuint32m1_t vidxu = __riscv_vid_v_u32m1(vl);
        vidxu = __riscv_vadd_vx_u32m1(vidxu, (uint32_t)i, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidxu);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(va, vidx, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vnew, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(init, vlmax);
    vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
