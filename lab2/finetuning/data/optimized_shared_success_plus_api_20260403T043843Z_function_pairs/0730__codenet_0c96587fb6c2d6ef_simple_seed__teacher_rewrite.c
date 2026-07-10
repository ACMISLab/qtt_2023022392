/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0730
 * Dataset record id: teacher::codenet_0c96587fb6c2d6ef_simple_seed::grounded_direct_v1
 * sample_id: codenet_0c96587fb6c2d6ef_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void makelist(int *restrict list, int x, int max) {
    for (int i = x; i <= max; ++i) {
        int v = list[i - x] + 1;
        list[i] = (list[i] < v) ? list[i] : v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void makelist(int *restrict list, int x, int max)
{
    if (x > max) return;
    if (x == 0) return;

    if (x == 1 || x == -1) {
        for (int i = x; i <= max; ++i) {
            int v = list[i - x] + 1;
            list[i] = (list[i] < v) ? list[i] : v;
        }
        return;
    }

    int i = x;
    int64_t dist64 = (x < 0) ? -(int64_t)x : (int64_t)x;
    size_t dist = (size_t)dist64;

    while (i <= max) {
        size_t remaining = (size_t)(max - i + 1);
        size_t avl = (remaining < dist) ? remaining : dist;
        size_t vl = __riscv_vsetvl_e32m1(avl);

        const int32_t *src = (const int32_t *)(list + (i - x));
        int32_t *dst = (int32_t *)(list + i);

        vint32m1_t vsrc = __riscv_vle32_v_i32m1(src, vl);
        vint32m1_t v = __riscv_vadd_vx_i32m1(vsrc, 1, vl);
        vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)dst, vl);
        vint32m1_t vnew = __riscv_vmin_vv_i32m1(vold, v, vl);
        __riscv_vse32_v_i32m1(dst, vnew, vl);

        i += (int)vl;
    }
}
