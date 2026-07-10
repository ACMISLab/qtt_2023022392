/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2439
 * Dataset record id: teacher::codenet_585dfdc95b1f9846_simple_seed::grounded_direct_v1
 * sample_id: codenet_585dfdc95b1f9846_simple_seed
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
int mark_squares_up_to_n(int n, int *restrict ans) {
    int num = 0;
    while ((long long)num * num <= n) {
        int idx = num * num;
        ans[idx] = 1;
        ++num;
    }
    --num;
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_squares_up_to_n(int n, int *restrict ans)
{
    int max_num = 0;

    {
        int lo = 0;
        int hi = 46340;
        int best = -1;
        while (lo <= hi) {
            int mid = lo + ((hi - lo) >> 1);
            long long sq = (long long)mid * (long long)mid;
            if (sq <= (long long)n) {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        max_num = best;
    }

    for (int k = 0; k <= max_num; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_num - k + 1));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        vuint64m2_t vsq = __riscv_vwmulu_vv_u64m2(vk, vk, vl);
        vuint64m2_t vaddr = __riscv_vsll_vx_u64m2(vsq, 2, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vsuxei64_v_i32m1((int32_t *)ans, vaddr, vone, vl);

        k += (int)vl;
    }

    return max_num;
}
