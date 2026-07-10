/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1236
 * Dataset record id: teacher::codenet_2b994441f266c1a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b994441f266c1a1_simple_seed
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
int propagate_dp_step(const int *dp_prev, int *dp_cur, int n, int step) {
    int ans = 0;
    for (int j = 0; j + step <= n; ++j) {
        int v = dp_prev[j];
        int idx = j + step;
        dp_cur[idx] = dp_cur[idx] | v;
        ans += v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_dp_step(const int *dp_prev, int *dp_cur, int n, int step) {
    if (step >= 0 && step <= n) {
        const int count = n - step + 1;

        uintptr_t r0 = (uintptr_t)dp_prev;
        uintptr_t r1 = r0 + (uintptr_t)count * (uintptr_t)sizeof(int);
        uintptr_t w0 = (uintptr_t)(dp_cur + step);
        uintptr_t w1 = w0 + (uintptr_t)count * (uintptr_t)sizeof(int);

        if (!(r0 < w1 && w0 < r1)) {
            const int32_t *src = (const int32_t *)dp_prev;
            int32_t *dst = (int32_t *)(dp_cur + step);

            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            int j = 0;
            for (; j + (int)vl <= count; j += (int)vl) {
                vint32m1_t vprev = __riscv_vle32_v_i32m1(src + j, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(dst + j, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vprev, vl);
                __riscv_vse32_v_i32m1(dst + j, __riscv_vor_vv_i32m1(vcur, vprev, vl), vl);
            }

            const int remaining = count - j;
            if (remaining) {
                size_t vl_tail = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(src + j, vl_tail);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(dst + j, vl_tail);
                vsum = __riscv_vadd_vv_i32m1(vsum, vprev, vl_tail);
                __riscv_vse32_v_i32m1(dst + j, __riscv_vor_vv_i32m1(vcur, vprev, vl_tail),
                                     vl_tail);
            }

            vl = __riscv_vsetvl_e32m1(vl);
            vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(
                vsum, __riscv_vmv_v_x_i32m1(0, vl), vl);
            return __riscv_vmv_x_s_i32m1_i32(vtot);
        }
    }

    int ans = 0;
    for (int j = 0; j + step <= n; ++j) {
        int v = dp_prev[j];
        int idx = j + step;
        dp_cur[idx] = dp_cur[idx] | v;
        ans += v;
    }
    return ans;
}
