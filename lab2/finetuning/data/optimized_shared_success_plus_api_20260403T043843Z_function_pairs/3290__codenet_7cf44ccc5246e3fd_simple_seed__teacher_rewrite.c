/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3290
 * Dataset record id: teacher::codenet_7cf44ccc5246e3fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_7cf44ccc5246e3fd_simple_seed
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
int simple_grid_path_distance(const char *a, int n, int m, int start_idx, int target_idx, int *dp) {
    int total = n * m;
    int i = start_idx;
    int step = 0;
    int stride;
    if (start_idx < 0 || start_idx >= total || target_idx < 0 || target_idx >= total) return -1;
    if (a[start_idx] == 'X' || a[target_idx] == 'X') return -1;
    stride = (target_idx >= start_idx) ? 1 : -1;
    dp[start_idx] = 0;
    while (i != target_idx) {
        i += stride;
        if (a[i] == 'X') return -1;
        ++step;
        dp[i] = step;
    }
    return dp[target_idx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_grid_path_distance(const char *a, int n, int m, int start_idx, int target_idx, int *dp)
{
    int total = n * m;
    if (start_idx < 0 || start_idx >= total || target_idx < 0 || target_idx >= total) return -1;
    if (a[start_idx] == 'X' || a[target_idx] == 'X') return -1;

    dp[start_idx] = 0;
    if (start_idx == target_idx) return dp[target_idx];

    int stride = (target_idx >= start_idx) ? 1 : -1;
    int32_t *dp32 = (int32_t *)dp;

    if (stride > 0) {
        int i = start_idx + 1;
        int step = 1;
        while (i <= target_idx) {
            int remaining = target_idx - i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            int hit = -1;
            for (int k = 0; k < (int)vl; ++k) {
                if (a[i + k] == 'X') {
                    hit = k;
                    break;
                }
            }

            size_t fill = (hit >= 0) ? (size_t)hit : vl;
            if (fill) {
                size_t vl2 = __riscv_vsetvl_e32m1(fill);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl2);
                vuint32m1_t vdp = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vl2);
                __riscv_vse32_v_u32m1((uint32_t *)(dp32 + i), vdp, vl2);

                i += (int)vl2;
                step += (int)vl2;
            }

            if (hit >= 0) return -1;
        }
        return dp[target_idx];
    }

    int cur = start_idx - 1;
    int step = 1;
    while (cur >= target_idx) {
        int remaining = cur - target_idx + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        int low = cur - (int)vl + 1;

        int hit_idx = -1;
        for (int idx = cur; idx >= low; --idx) {
            if (a[idx] == 'X') {
                hit_idx = idx;
                break;
            }
        }

        int out_low = (hit_idx >= 0) ? (hit_idx + 1) : low;
        int len = (hit_idx >= 0) ? (cur - hit_idx) : (int)vl;
        if (len > 0) {
            size_t vl2 = __riscv_vsetvl_e32m1((size_t)len);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl2);
            vint32m1_t vidoff = __riscv_vreinterpret_v_u32m1_i32m1(vid);

            int base_val = step + (int)vl2 - 1;
            vint32m1_t vbase = __riscv_vmv_v_x_i32m1((int32_t)base_val, vl2);
            vint32m1_t vdp = __riscv_vsub_vv_i32m1(vbase, vidoff, vl2);
            __riscv_vse32_v_i32m1(dp32 + out_low, vdp, vl2);
        }

        if (hit_idx >= 0) return -1;

        step += (int)vl;
        cur = low - 1;
    }
    return dp[target_idx];
}
