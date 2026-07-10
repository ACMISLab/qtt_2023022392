/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7005
 * Dataset record id: teacher::codenet_a6f6061da7f786a7_simple_seed::grounded_direct_v1
 * sample_id: codenet_a6f6061da7f786a7_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int bfs(int *d, int rows, int cols, int start, int end) {
    int total = rows * cols;
    int inf = 2147483647;
    for (int i = 0; i < total; ++i) {
        d[i] = inf;
    }
    if (start < 0 || end < 0 || start >= total || end >= total) {
        return -1;
    }
    d[start] = 0;
    int step = (end >= start) ? 1 : -1;
    for (int idx = start + step, dist = 1; idx != end + step; idx += step, ++dist) {
        d[idx] = dist;
    }
    return d[end];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int *d, int rows, int cols, int start, int end)
{
    int total = rows * cols;
    int inf = 2147483647;

    if (total > 0) {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)d + i, v, vl);
            i += (int)vl;
        }
    }

    if (start < 0 || end < 0 || start >= total || end >= total) {
        return -1;
    }

    int lo = (start < end) ? start : end;
    int hi = (start < end) ? end : start;

    int off = 0;
    int count = hi - lo + 1;
    while (off < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - off));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(lo + off), vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vidx, (int32_t)start, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + lo + off), vabs, vl);
        off += (int)vl;
    }

    return d[end];
}
