/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2761
 * Dataset record id: teacher::codenet_65fa81d38f78ff7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_65fa81d38f78ff7d_simple_seed
 * split: train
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
int clear_and_count_neighbors(int *f, int w, int h, int x, int y) {
    int count = 0;
    for (int i = 0; i < 9; ++i) {
        int dx = i % 3 - 1;
        int dy = i / 3 - 1;
        int nx = x + dx;
        int ny = y + dy;
        int take = (i != 4);
        int valid = take && (nx >= 0) && (nx < w) && (ny >= 0) && (ny < h);
        int v = valid ? f[ny * w + nx] : 0;
        count += (v == 1);
    }
    f[y * w + x] = 0;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_and_count_neighbors(int *f, int w, int h, int x, int y)
{
    int count = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        int ny = y + dy;
        if (ny < 0 || ny >= h) continue;

        int start_x = x - 1;
        int end_x = x + 2;
        if (start_x < 0) start_x = 0;
        if (end_x > w) end_x = w;
        if (start_x >= end_x) continue;

        int seg_len = end_x - start_x;

        size_t vl = __riscv_vsetvl_e32m1((size_t)seg_len);
        const int32_t *base = (const int32_t *)(f + (ny * w + start_x));
        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        vbool32_t is_one = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        count += (int)__riscv_vcpop_m_b32(is_one, vl);

        if (dy == 0) {
            count -= (f[y * w + x] == 1);
        }
    }

    f[y * w + x] = 0;
    return count;
}
