/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3149
 * Dataset record id: teacher::codenet_7784b8961a9aadda_simple_seed::grounded_direct_v1
 * sample_id: codenet_7784b8961a9aadda_simple_seed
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
int fill_segment_if_all_equal(int *row, int start, int end, int used, int all_equal) {
    int write = all_equal != 0;
    for (int j = start; j <= end; ++j) {
        int v = used - (j - start);
        row[j] = write * v + (1 - write) * row[j];
    }
    return used - write * (end - start + 1);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_segment_if_all_equal(int *row, int start, int end, int used, int all_equal)
{
    int span = end - start + 1;

    if (all_equal == 0) {
        return used;
    }

    if (start <= end) {
        int n = span;
        int i = 0;
        int32_t *base = (int32_t *)(row + start);

        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vint32m1_t idx_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vidx);

            vint32m1_t vbase = __riscv_vmv_v_x_i32m1((int32_t)used, vl);
            vint32m1_t vvals = __riscv_vsub_vv_i32m1(vbase, idx_i32, vl);

            __riscv_vse32_v_i32m1(base + i, vvals, vl);
            i += (int)vl;
        }
    }

    return used - span;
}
