/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2297
 * Dataset record id: teacher::codenet_5321888947060768_simple_seed::grounded_direct_v1
 * sample_id: codenet_5321888947060768_simple_seed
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
int bfs(const int *grid, int sx, int sy, int gx, int gy){
    int w;
    int start;
    int goal;
    int step;
    int idx;
    int dist = 0;
    if (!grid || sx < 0 || sy < 0 || gx < 0 || gy < 0) return -1;
    w = (sx > gx ? sx : gx) + 1;
    start = sy * w + sx;
    goal = gy * w + gx;
    step = (start <= goal) ? 1 : -1;
    for (idx = start; idx != goal + step; idx += step) {
        if (*(grid + idx) == 0) return -1;
        if (idx != goal) ++dist;
    }
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(const int *grid, int sx, int sy, int gx, int gy)
{
    if (!grid || sx < 0 || sy < 0 || gx < 0 || gy < 0) return -1;

    const int w = (sx > gx ? sx : gx) + 1;
    const int start = sy * w + sx;
    const int goal = gy * w + gx;

    const int lo = (start <= goal) ? start : goal;
    const int hi = (start <= goal) ? goal : start;
    int n = hi - lo + 1;

    const int32_t *p = (const int32_t *)grid + lo;
    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)n);
        vint32m4_t v = __riscv_vle32_v_i32m4(p, vl);
        vbool8_t mz = __riscv_vmseq_vx_i32m4_b8(v, 0, vl);
        long first = __riscv_vfirst_m_b8(mz, vl);
        if (first >= 0) {
            return -1;
        }
        p += (ptrdiff_t)vl;
        n -= (int)vl;
    }

    return hi - lo;
}
