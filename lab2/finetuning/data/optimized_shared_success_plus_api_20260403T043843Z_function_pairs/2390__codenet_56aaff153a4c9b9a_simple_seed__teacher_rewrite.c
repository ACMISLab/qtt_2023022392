/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2390
 * Dataset record id: teacher::codenet_56aaff153a4c9b9a_simple_seed::grounded_direct_v1
 * sample_id: codenet_56aaff153a4c9b9a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int fill_unused_cells(int H, int W, const unsigned char *restrict used_mask, int *restrict C, int used) {
    int n = H * W;
    for (int i = 0; i < n; ++i) {
        if (!used_mask[i]) {
            C[i] = used;
            --used;
        }
    }
    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_unused_cells(int H, int W, const unsigned char *restrict used_mask, int *restrict C, int used)
{
    int n = H * W;
    if (n <= 0) return used;
    int i = 0;

    while (i < n) {
        if (used_mask[i]) {
            ++i;
            continue;
        }

        int start = i;
        do { ++i; } while (i < n && !used_mask[i]);
        int run_len = i - start;

        int off = start;
        int remaining = run_len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vuint32m1_t vidx_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
            vint32m1_t vused = __riscv_vmv_v_x_i32m1((int32_t)used, vl);
            vint32m1_t vval = __riscv_vsub_vv_i32m1(vused, vidx, vl);

            __riscv_vse32_v_i32m1((int32_t *)(C + off), vval, vl);

            off += (int)vl;
            used -= (int)vl;
            remaining -= (int)vl;
        }
    }

    return used;
}
