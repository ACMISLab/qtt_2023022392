/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4096
 * Dataset record id: teacher::codenet_9d5aff8b20bed740_simple_seed::grounded_direct_v1
 * sample_id: codenet_9d5aff8b20bed740_simple_seed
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
void solve(int *D, int max) {
    for (int i = 0; i < max; i++) {
        D[i * max + i] = 0;
    }
    for (int k = 0; k < max; k++) {
        int row_base = k * max;
        int running = 0;
        for (int j = 0; j < max; j++) {
            running += D[row_base + j];
            D[row_base + j] = running;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int *D, int max)
{
    if (max <= 0) return;

    for (int i = 0; i < max; i++) {
        D[i * max + i] = 0;
    }

    for (int k = 0; k < max; k++) {
        int *row = D + (k * max);
        int running = 0;

        for (int j = 0; j < max;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max - j));

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t prefix = v;
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vuint32m1_t idx = __riscv_vsub_vx_u32m1(vid, (uint32_t)offset, vl);
                vint32m1_t shifted = __riscv_vrgather_vv_i32m1(prefix, idx, vl);
                prefix = __riscv_vadd_vv_i32m1(prefix, shifted, vl);
            }

            if (running != 0) {
                prefix = __riscv_vadd_vx_i32m1(prefix, (int32_t)running, vl);
            }
            __riscv_vse32_v_i32m1((int32_t *)(row + j), prefix, vl);

            running = row[j + (int)vl - 1];
            j += (int)vl;
        }
    }
}
