/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1243
 * Dataset record id: teacher::codenet_2c4376be7e4a7b89_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c4376be7e4a7b89_simple_seed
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
void init(int (*restrict ans)[2], int max, int inf) {
    for (int i = 1; i < max; ++i) {
        ans[i][0] = inf;
        ans[i][1] = inf;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int (*restrict ans)[2], int max, int inf)
{
    if (max <= 1) return;

    int32_t *base = (int32_t *)&ans[1][0];
    size_t n = (size_t)(max - 1) * 2;

    size_t off = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m8();
    vint32m8_t vfill = __riscv_vmv_v_x_i32m8((int32_t)inf, vlmax);
    for (; off + vlmax <= n; off += vlmax) {
        __riscv_vse32_v_i32m8(base + off, vfill, vlmax);
    }
    if (off < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - off);
        vint32m8_t vtail = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8(base + off, vtail, vl);
    }
}
