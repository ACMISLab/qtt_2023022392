/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1803
 * Dataset record id: teacher::codenet_40982e87b0223d75_simple_seed::grounded_direct_v1
 * sample_id: codenet_40982e87b0223d75_simple_seed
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
int bfs(int g, int *que, int qlen, int xx) {
    int i = 0;
    while (i < qlen) {
        que[i] = 0;
        ++i;
    }
    if (qlen > 0) {
        que[0] = xx;
    }
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int g, int *que, int qlen, int xx)
{
    if (qlen <= 0) {
        return g;
    }

    int32_t *q32 = (int32_t *)que;
    size_t n = (size_t)qlen;
    size_t off = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m8();
    vint32m8_t vzero8 = __riscv_vmv_v_x_i32m8(0, vlmax);
    for (; off + vlmax <= n; off += vlmax) {
        __riscv_vse32_v_i32m8(q32 + off, vzero8, vlmax);
    }
    if (off < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - off);
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(q32 + off, vzero, vl);
    }

    que[0] = xx;
    return g;
}
