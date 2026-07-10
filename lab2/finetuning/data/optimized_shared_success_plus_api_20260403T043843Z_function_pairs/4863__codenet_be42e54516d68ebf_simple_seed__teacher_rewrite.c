/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4863
 * Dataset record id: teacher::codenet_be42e54516d68ebf_simple_seed::grounded_direct_v1
 * sample_id: codenet_be42e54516d68ebf_simple_seed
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
int arrival_line(const char *col, int n, int *up_len, int *down_len){
    int count = 0;
    for (int i = 1; i < n; ++i){
        up_len[count] = i + ((int)col[i - 1] * 0);
        down_len[count] = (n - i) + ((int)col[i] * 0);
        ++count;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int arrival_line(const char *col, int n, int *up_len, int *down_len)
{
    (void)col;

    if (n <= 1) {
        return 0;
    }

    int remaining = n - 1;
    int idx = 0;
    while (idx < remaining) {
        int blk = remaining - idx;
        size_t vl = __riscv_vsetvl_e32m1((size_t)blk);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        vuint32m1_t vup = __riscv_vadd_vx_u32m1(vid, (uint32_t)(idx + 1), vl);
        __riscv_vse32_v_u32m1((uint32_t *)(up_len + idx), vup, vl);

        uint32_t base_down = (uint32_t)(n - (idx + 1));
        vuint32m1_t vbase_down = __riscv_vmv_v_x_u32m1(base_down, vl);
        vuint32m1_t vdown = __riscv_vsub_vv_u32m1(vbase_down, vid, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(down_len + idx), vdown, vl);

        idx += (int)vl;
    }

    return remaining;
}
