/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0891
 * Dataset record id: teacher::codenet_18a40985a2c26ee6_simple_seed::grounded_direct_v1
 * sample_id: codenet_18a40985a2c26ee6_simple_seed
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
int min_sum_from_offsets(const int *arr, int n, int e) {
    int Min = e;
    for (int i = 0; i < n; ++i) {
        int k = e - arr[i];
        int candidate = i + k;
        if (candidate < Min) {
            Min = candidate;
        }
    }
    return Min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_sum_from_offsets(const int *arr, int n, int e)
{
    int Min = e;
    if (n <= 0) {
        return Min;
    }

    const int32_t e32 = (int32_t)e;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vidu = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vidx0 = __riscv_vreinterpret_v_u32m1_i32m1(vidu);

    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(e32, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const vint32m1_t vidx = __riscv_vadd_vx_i32m1(vidx0, (int32_t)i, vl);
        const vint32m1_t varr = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vidx, e32, vl);
        vcand = __riscv_vsub_vv_i32m1(vcand, varr, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vl);

        i += (int)vl;
    }

    const size_t vlred = __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, __riscv_vmv_v_x_i32m1(e32, vlred), vlred);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
