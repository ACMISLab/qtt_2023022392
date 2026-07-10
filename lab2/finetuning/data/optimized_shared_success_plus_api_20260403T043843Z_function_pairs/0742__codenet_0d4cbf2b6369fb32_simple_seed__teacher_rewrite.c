/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0742
 * Dataset record id: teacher::codenet_0d4cbf2b6369fb32_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d4cbf2b6369fb32_simple_seed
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
int hoge(int *P, int *memo, int *mome, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        memo[i] = i;
        mome[i] = i;
        long long t = (long long)i + 1;
        long long p = t * (t + 1) * (t + 2) / 6;
        if (p < n) {
            P[count] = (int)p;
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int hoge(int *P, int *memo, int *mome, int n) {
    if (n <= 0) {
        return 0;
    }

    int count = 0;
    int i = 0;
    for (; i < n; ++i) {
        memo[i] = i;
        mome[i] = i;

        long long t = (long long)i + 1;
        long long p = t * (t + 1) * (t + 2) / 6;
        if (p < (long long)n) {
            P[count] = (int)p;
            ++count;
        } else {
            ++i;
            break;
        }
    }

    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vuint32m8_t vidx = __riscv_vid_v_u32m8(vl);
        vidx = __riscv_vadd_vx_u32m8(vidx, (uint32_t)i, vl);
        __riscv_vse32_v_u32m8((uint32_t *)(memo + i), vidx, vl);
        __riscv_vse32_v_u32m8((uint32_t *)(mome + i), vidx, vl);
        i += (int)vl;
    }

    return count;
}
