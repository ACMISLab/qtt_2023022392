/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1634
 * Dataset record id: teacher::codenet_3a544787024a4f13_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a544787024a4f13_simple_seed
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
int solve(int n, const int *a){
    int e = 1000000;
    for (int i = 0; i < n; ++i) {
        int v = a[i] + i;
        if (v < e) {
            e = v;
        }
    }
    return e;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, const int *a)
{
    if (n <= 0) {
        return 1000000;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vminv = __riscv_vmv_v_x_i32m1(1000000, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vid);
        vidx = __riscv_vadd_vx_i32m1(vidx, i, vl);

        vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vidx, vl);
        vminv = __riscv_vmin_vv_i32m1(vminv, vs, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(1000000, vlmax);
    vint32m1_t vres = __riscv_vredmin_vs_i32m1_i32m1(vminv, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vres);
}
