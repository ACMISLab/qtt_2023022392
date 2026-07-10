/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3604
 * Dataset record id: teacher::codenet_8a796f534ffbf773_simple_seed::grounded_direct_v1
 * sample_id: codenet_8a796f534ffbf773_simple_seed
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
int solve(const int *arr, int n, int e) {
    int mi = e;
    for (int i = 0; i < n; ++i) {
        int t = e - arr[i] + i;
        mi = t < mi ? t : mi;
    }
    return mi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int n, int e)
{
    if (n <= 0) {
        return e;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t ve = __riscv_vmv_v_x_i32m1((int32_t)e, vlmax);
    vint32m1_t vmin = ve;

    size_t i = 0;
    while (i < (size_t)n) {
        const size_t remaining = (size_t)n - i;

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const vint32m1_t va = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(arr + i), vlmax);

        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vid);
        vidx = __riscv_vadd_vx_i32m1(vidx, (int32_t)i, vlmax);
        const vint32m1_t vt = __riscv_vsub_vv_i32m1(__riscv_vadd_vv_i32m1(ve, vidx, vlmax), va, vlmax);

        vmin = __riscv_vmin_vv_i32m1_m(m, vmin, vt, vlmax);
        i += vlmax;
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INT_MAX, vlmax);
    const vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
