/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2303
 * Dataset record id: teacher::codenet_53adef6be307da9e_simple_seed::grounded_direct_v1
 * sample_id: codenet_53adef6be307da9e_simple_seed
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
void simple_seed(int n, const int *a, int memo[][21]) {
    if (n < 2) return;
    if (a[0] >= 0 && a[0] <= 20) memo[0][a[0]] = 1;

    for (int i = 1; i < n - 1; i++) {
        for (int j = 0; j <= 20; j++) {
            int add = j + a[i];
            int sub = j - a[i];
            if (add >= 0 && add <= 20) memo[i][add] += memo[i - 1][j];
            if (sub >= 0 && sub <= 20) memo[i][sub] += memo[i - 1][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int n, const int *a, int memo[][21])
{
    if (n < 2) return;

    int a0 = a[0];
    if ((unsigned)a0 <= 20u) memo[0][a0] = 1;

    for (int i = 1; i < n - 1; i++) {
        int x = a[i];
        if (x > 20 || x < -20) continue;

        int32_t *cur_row = (int32_t *)&memo[i][0];
        const int32_t *prev_row = (const int32_t *)&memo[i - 1][0];

        int start1 = (x > 0) ? x : 0;
        int end1 = 20 + x;
        if (end1 > 20) end1 = 20;
        if (start1 <= end1) {
            int k = start1;
            while (k <= end1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end1 - k + 1));
                int32_t *curp = cur_row + k;
                const int32_t *prevp = prev_row + (k - x);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(curp, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prevp, vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
                __riscv_vse32_v_i32m1(curp, vcur, vl);
                k += (int)vl;
            }
        }

        int start2 = ((-x) > 0) ? (-x) : 0;
        int end2 = 20 - x;
        if (end2 > 20) end2 = 20;
        if (start2 <= end2) {
            int k = start2;
            while (k <= end2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end2 - k + 1));
                int32_t *curp = cur_row + k;
                const int32_t *prevp = prev_row + (k + x);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(curp, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prevp, vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
                __riscv_vse32_v_i32m1(curp, vcur, vl);
                k += (int)vl;
            }
        }
    }
}
