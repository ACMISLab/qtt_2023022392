/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1261
 * Dataset record id: teacher::codenet_2ceb1216facf4bef_simple_seed::grounded_direct_v1
 * sample_id: codenet_2ceb1216facf4bef_simple_seed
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
void update_ans_step(int i, int x, int ans[21], int memo[21]) {
    if (i == 0) {
        ans[x]++;
        return;
    }
    for (int j = 0; j < 21; ++j) {
        int v = ans[j];
        int p = j + x;
        int m = j - x;
        if ((unsigned)p <= 20u) {
            memo[p] += v;
        }
        if ((unsigned)m <= 20u) {
            memo[m] += v;
        }
    }
    for (int j = 0; j < 21; ++j) {
        ans[j] = memo[j];
        memo[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_ans_step(int i, int x, int ans[21], int memo[21])
{
    if (i == 0) {
        ans[x]++;
        return;
    }

    if (x == 0) {
        for (int k = 0; k < 21; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(21 - k));
            vint32m1_t vmemo = __riscv_vle32_v_i32m1((const int32_t *)(memo + k), vl);
            vint32m1_t vans = __riscv_vle32_v_i32m1((const int32_t *)(ans + k), vl);
            vint32m1_t v2 = __riscv_vadd_vv_i32m1(vans, vans, vl);
            vmemo = __riscv_vadd_vv_i32m1(vmemo, v2, vl);
            __riscv_vse32_v_i32m1((int32_t *)(memo + k), vmemo, vl);
            k += (int)vl;
        }
    } else {
        int start, end;

        start = x;
        if (start < 0) start = 0;
        end = 20 + x;
        if (end > 20) end = 20;
        for (int k = start; k <= end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - k + 1));
            vint32m1_t vmemo = __riscv_vle32_v_i32m1((const int32_t *)(memo + k), vl);
            vint32m1_t vans = __riscv_vle32_v_i32m1((const int32_t *)(ans + (k - x)), vl);
            vmemo = __riscv_vadd_vv_i32m1(vmemo, vans, vl);
            __riscv_vse32_v_i32m1((int32_t *)(memo + k), vmemo, vl);
            k += (int)vl;
        }

        start = -x;
        if (start < 0) start = 0;
        end = 20 - x;
        if (end > 20) end = 20;
        for (int k = start; k <= end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - k + 1));
            vint32m1_t vmemo = __riscv_vle32_v_i32m1((const int32_t *)(memo + k), vl);
            vint32m1_t vans = __riscv_vle32_v_i32m1((const int32_t *)(ans + (k + x)), vl);
            vmemo = __riscv_vadd_vv_i32m1(vmemo, vans, vl);
            __riscv_vse32_v_i32m1((int32_t *)(memo + k), vmemo, vl);
            k += (int)vl;
        }
    }

    for (int j = 0; j < 21; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(21 - j));
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(memo + j), vl);
        __riscv_vse32_v_i32m1((int32_t *)(ans + j), vm, vl);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(memo + j), vz, vl);
        j += (int)vl;
    }
}
