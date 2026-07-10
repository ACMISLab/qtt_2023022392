/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2298
 * Dataset record id: teacher::codenet_533ccb86ef7ab7c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_533ccb86ef7ab7c2_simple_seed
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
void simple_seed(int *restrict ans, const int *restrict v, int m, int maxn) {
    for (int i = 0; i < maxn; ++i) {
        ans[i] = i;
    }
    for (int i = 1; i < m; ++i) {
        int step = v[i];
        for (int j = step; j < maxn; ++j) {
            int cand = ans[j - step] + 1;
            ans[j] = (ans[j] < cand) ? ans[j] : cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict ans, const int *restrict v, int m, int maxn)
{
    for (int i = 0; i < maxn; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(maxn - i));
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t vbase = __riscv_vadd_vx_u32m4(vid, (uint32_t)i, vl);
        __riscv_vse32_v_i32m4((int32_t *)ans + i, __riscv_vreinterpret_v_u32m4_i32m4(vbase), vl);
        i += (int)vl;
    }

    int32_t *a = (int32_t *)ans;

    for (int i = 1; i < m; ++i) {
        int step = v[i];
        if (step <= 0 || step >= maxn) {
            continue;
        }

        for (int j = step; j < maxn; ) {
            size_t remaining = (size_t)(maxn - j);
            size_t chunk = remaining;
            if ((size_t)step < chunk) chunk = (size_t)step;
            size_t vl = __riscv_vsetvl_e32m4(chunk);

            vint32m4_t vprev = __riscv_vle32_v_i32m4((const int32_t *)(a + (j - step)), vl);
            vint32m4_t vcand = __riscv_vadd_vx_i32m4(vprev, 1, vl);
            vint32m4_t vcur = __riscv_vle32_v_i32m4((const int32_t *)(a + j), vl);
            vint32m4_t vout = __riscv_vmin_vv_i32m4(vcur, vcand, vl);
            __riscv_vse32_v_i32m4(a + j, vout, vl);

            j += (int)vl;
        }
    }
}
