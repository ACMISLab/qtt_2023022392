/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6690
 * Dataset record id: teacher::codenet_27630a0430120c58_simple_seed::grounded_direct_v1
 * sample_id: codenet_27630a0430120c58_simple_seed
 * split: val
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
int simple_seed_min_cost(const int *arr, int *out, int n, int e) {
    if (e == 0 || n <= 0) return 0;
    int ans = e;
    for (int i = 0; i < n; ++i) {
        int x = arr[i];
        int candidate = i + x + (e - x * x);
        out[i] = candidate;
        if (candidate < ans) ans = candidate;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_min_cost(const int *arr, int *out, int n, int e)
{
    if (e == 0 || n <= 0) return 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(e, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vx, vx, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid);

        vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vx, vid_i32, vl);
        vtmp = __riscv_vadd_vx_i32m1(vtmp, (int32_t)e, vl);
        vint32m1_t vcand = __riscv_vsub_vv_i32m1(vtmp, vsq, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vcand, vl);
        vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vcand, vl);

        i += (int)vl;
    }

    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
    vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vmax, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
