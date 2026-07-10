/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0749
 * Dataset record id: teacher::codenet_0d9b6365dcdb14dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d9b6365dcdb14dd_simple_seed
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
int solve(int e, const int *values, int n) {
    int mi = e;
    for (int i = 0; i < n; ++i) {
        int cand = e - values[i] + i;
        if (cand < mi) {
            mi = cand;
        }
    }
    return mi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int e, const int *values, int n)
{
    if (n <= 0) return e;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)e, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vval = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);

        vuint32m1_t vidu = __riscv_vid_v_u32m1(vl);
        vidu = __riscv_vadd_vx_u32m1(vidu, (uint32_t)i, vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vidu);

        vint32m1_t vsum = __riscv_vadd_vx_i32m1(vid, (int32_t)e, vl);
        vint32m1_t vcand = __riscv_vsub_vv_i32m1(vsum, vval, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vl);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)0x7fffffff, 1);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
