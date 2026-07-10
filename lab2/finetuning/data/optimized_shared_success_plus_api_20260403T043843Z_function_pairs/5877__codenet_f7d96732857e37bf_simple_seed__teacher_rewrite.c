/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5877
 * Dataset record id: teacher::codenet_f7d96732857e37bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_f7d96732857e37bf_simple_seed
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
int detect_run_value(const int *restrict g, int width, int height, int x, int y) {
    if (x < 0 || y < 0 || x >= width || y >= height) {
        return 0;
    }

    int row = y * width;
    int idx = row + x;
    if (g[idx] == 0) {
        return 0;
    }

    int res = g[idx];
    int cnt = 0;
    while (x + cnt < width && g[idx] == g[row + x + cnt]) {
        ++cnt;
    }

    if (cnt < 3) {
        return 0;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_run_value(const int *restrict g, int width, int height, int x, int y)
{
    if (x < 0 || y < 0 || x >= width || y >= height) {
        return 0;
    }

    int row = y * width;
    int start = row + x;

    int res = g[start];
    if (res == 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)(g + start);
    int remaining = width - x;
    int cnt = 0;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vbool32_t mm = __riscv_vmsne_vx_i32m1_b32(v, (int32_t)res, vl);
        long first = __riscv_vfirst_m_b32(mm, vl);
        if (first < 0) {
            cnt += (int)vl;
            p += vl;
            remaining -= (int)vl;
        } else {
            cnt += (int)first;
            break;
        }
    }

    if (cnt < 3) {
        return 0;
    }
    return res;
}
