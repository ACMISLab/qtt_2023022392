/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5429
 * Dataset record id: teacher::codenet_d80182c408755b82_simple_seed::grounded_direct_v1
 * sample_id: codenet_d80182c408755b82_simple_seed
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
int simple_seed(const int *restrict diffs_seq, int n, int *restrict vst) {
    int cnt = 0;
    int pre = -1;
    while (cnt < n) {
        int diffs = diffs_seq[cnt];
        vst[diffs] = cnt;
        pre = diffs;
        ++cnt;
    }
    return pre;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict diffs_seq, int n, int *restrict vst)
{
    if (n <= 0) return -1;

    int pre = diffs_seq[n - 1];

    int cnt = 0;
    while (cnt < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - cnt));

        vuint32m1_t vdiffs =
            __riscv_vle32_v_u32m1((const uint32_t *)(diffs_seq + cnt), vl);
        vuint32m1_t voffs = __riscv_vsll_vx_u32m1(vdiffs, 2, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vcnt = __riscv_vadd_vx_u32m1(vid, (uint32_t)cnt, vl);

        __riscv_vsoxei32_v_u32m1((uint32_t *)vst, voffs, vcnt, vl);

        cnt += (int)vl;
    }

    return pre;
}
