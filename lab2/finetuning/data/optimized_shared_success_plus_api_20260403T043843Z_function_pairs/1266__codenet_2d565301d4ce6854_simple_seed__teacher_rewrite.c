/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1266
 * Dataset record id: teacher::codenet_2d565301d4ce6854_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d565301d4ce6854_simple_seed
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
int simple_path_step(const int *a, int size, int st, int en) {
    int i = st;
    int step = 0;
    int dir = 1 - 2 * (en < st);
    if (st < 0 || en < 0 || st >= size || en >= size) return 0;
    while (i != en) {
        if (a[i] < 0) return 0;
        i += dir;
        ++step;
    }
    return step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_step(const int *a, int size, int st, int en)
{
    if (st < 0 || en < 0 || st >= size || en >= size) return 0;
    if (st == en) return 0;

    const int32_t *base;
    int n;
    if (st < en) {
        base = (const int32_t *)(a + st);
        n = en - st;
    } else {
        base = (const int32_t *)(a + (en + 1));
        n = st - en;
    }

    size_t remaining = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(remaining);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)0x7fffffff, vlmax);

    size_t offset = 0;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1(base + offset, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
        offset += vl;
        remaining -= vl;
    }

    int32_t tmp[1];
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)0x7fffffff, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    __riscv_vse32_v_i32m1(tmp, vred, 1);
    if (tmp[0] < 0) return 0;

    return n;
}
