/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6780
 * Dataset record id: teacher::codenet_48dc8533ad0f7ddb_simple_seed::grounded_direct_v1
 * sample_id: codenet_48dc8533ad0f7ddb_simple_seed
 * split: val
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
void solve(int x, int y, const int *limits, const int *points, int *vis) {
    int w = limits[0];
    int h = limits[1];
    int n = limits[2];
    int stop = w + 1;
    int row = y * (w + 1);
    if (x > w || y > h) return;
    for (int i = 0; i < n; ++i) {
        int px = points[2 * i];
        int py = points[2 * i + 1];
        if (py == y && px >= x && px < stop) stop = px;
    }
    for (int cx = x; cx < stop; ++cx) {
        vis[row + cx] += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int x, int y, const int *limits, const int *points, int *vis)
{
    int w = limits[0];
    int h = limits[1];
    int n = limits[2];
    int stop = w + 1;
    int row = y * (w + 1);

    if (x > w || y > h)
        return;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1(stop, vlmax);
        vint32m1_t vstop = __riscv_vmv_v_x_i32m1(stop, vlmax);
        int i = 0;

        const long stride = (long)(2 * (int)sizeof(int));
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            const int *base = points + 2 * i;
            vint32m1_t vpx = __riscv_vlse32_v_i32m1((const int32_t *)(const void *)base, stride, vlmax);
            vint32m1_t vpy = __riscv_vlse32_v_i32m1((const int32_t *)(const void *)(base + 1), stride, vlmax);

            vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vpy, y, vlmax);
            vbool32_t mx = __riscv_vmsge_vx_i32m1_b32(vpx, x, vlmax);
            vbool32_t m = __riscv_vmand_mm_b32(my, mx, vlmax);

            vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vstop, vpx, m, vlmax);
            vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vlmax);
        }

        int tmp[vlmax];
        __riscv_vse32_v_i32m1((int32_t *)(void *)tmp, vmin, vlmax);
        for (size_t k = 0; k < vlmax; ++k) {
            if (tmp[k] < stop) {
                stop = tmp[k];
            }
        }

        for (; i < n; ++i) {
            int px = points[2 * i];
            int py = points[2 * i + 1];
            if (py == y && px >= x && px < stop)
                stop = px;
        }
    }

    int len = stop - x;
    if (len <= 0)
        return;

    int *dst = vis + row + x;
    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(dst + i), vl);
        v = __riscv_vadd_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(void *)(dst + i), v, vl);
        i += (int)vl;
    }
}
