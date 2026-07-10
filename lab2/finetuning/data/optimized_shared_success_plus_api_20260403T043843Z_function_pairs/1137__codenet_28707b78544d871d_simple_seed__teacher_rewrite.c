/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1137
 * Dataset record id: teacher::codenet_28707b78544d871d_simple_seed::grounded_direct_v1
 * sample_id: codenet_28707b78544d871d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed_case1(int a, int b, int ret, const int *restrict dp_col2, int *restrict memo, int memo_cols) {
    for (int i = 0; i * i <= a; ++i) {
        int candidate = dp_col2[a - i * i] + i;
        ret = (candidate < ret) ? candidate : ret;
    }
    memo[a * memo_cols + b] = ret;
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_case1(int a, int b, int ret, const int *restrict dp_col2, int *restrict memo, int memo_cols)
{
    int max_i = -1;
    if (a >= 0) {
        int lo = 0;
        int hi = 46340;
        while (lo <= hi) {
            int mid = lo + ((hi - lo) >> 1);
            int sq = mid * mid;
            if (sq <= a) {
                max_i = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }

    int n = max_i + 1;
    const int32_t *dp32 = (const int32_t *)dp_col2;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(ret, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vi = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), i, vl);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vi, vi, vl);
        vint32m1_t vidx = __riscv_vrsub_vx_i32m1(vsq, a, vl);

        vuint32m1_t bindex = __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vidx), (uint32_t)sizeof(int32_t), vl);
        vint32m1_t vdp = __riscv_vloxei32_v_i32m1(dp32, bindex, vl);

        vint32m1_t vcand = __riscv_vadd_vv_i32m1(vdp, vi, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vl);

        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(ret, vl);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vl);
    ret = __riscv_vmv_x_s_i32m1_i32(vred);

    memo[a * memo_cols + b] = ret;
    return ret;
}
