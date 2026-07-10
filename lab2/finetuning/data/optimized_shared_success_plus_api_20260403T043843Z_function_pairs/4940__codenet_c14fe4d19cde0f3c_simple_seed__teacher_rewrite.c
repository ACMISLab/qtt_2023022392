/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4940
 * Dataset record id: teacher::codenet_c14fe4d19cde0f3c_simple_seed::grounded_direct_v1
 * sample_id: codenet_c14fe4d19cde0f3c_simple_seed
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
int solve(int n, const int *p, int (*bfs)(int, int)) {
    int res = 0;
    for (int i = 1; i <= n; ++i) {
        res += bfs(p[i - 1], p[i]);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, const int *p, int (*bfs)(int, int))
{
    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t buf[vlmax];

    int i = 1;
    for (; i + (int)vlmax - 1 <= n; i += (int)vlmax) {
        for (size_t j = 0; j < vlmax; ++j) {
            const int idx = i + (int)j;
            buf[j] = (int32_t)bfs(p[idx - 1], p[idx]);
        }
        const vint32m1_t v = __riscv_vle32_v_i32m1(buf, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    if (i <= n) {
        const size_t rem = (size_t)(n - i + 1);
        for (size_t j = 0; j < rem; ++j) {
            const int idx = i + (int)j;
            buf[j] = (int32_t)bfs(p[idx - 1], p[idx]);
        }
        for (size_t j = rem; j < vlmax; ++j) {
            buf[j] = 0;
        }
        const vint32m1_t v = __riscv_vle32_v_i32m1(buf, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    const vint32m1_t red0 = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, red0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
