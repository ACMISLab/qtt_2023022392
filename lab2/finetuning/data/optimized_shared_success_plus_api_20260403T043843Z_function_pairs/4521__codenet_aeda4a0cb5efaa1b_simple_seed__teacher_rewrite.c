/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4521
 * Dataset record id: teacher::codenet_aeda4a0cb5efaa1b_simple_seed::grounded_direct_v1
 * sample_id: codenet_aeda4a0cb5efaa1b_simple_seed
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
int sum_used(int h, int w, const int used[h][w]) {
    int ans = 0;
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            ans += used[i][j];
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_used(int h, int w, const int used[h][w])
{
    if (h <= 0 || w <= 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)&used[0][0];
    size_t n = (size_t)h * (size_t)w;

    size_t vl0 = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        idx += vl;
    }

    vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vl0);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t tmp;
    __riscv_vse32_v_i32m1(&tmp, red, vl1);
    return (int)tmp;
}
