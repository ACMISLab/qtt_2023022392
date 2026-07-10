/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6290
 * Dataset record id: teacher::codenet_f67be6c0993940f6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_f67be6c0993940f6_simple_seed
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
int simple_seed_mark(int *a, int n, int idx) {
    if (a[idx] == 0) return 0;
    a[idx] = 0;
    int ans = 0;
    for (int i = 0; i < n; i++) {
        ans += (a[i] != 0);
    }
    return 1 + ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_mark(int *a, int n, int idx)
{
    if (a[idx] == 0)
        return 0;

    a[idx] = 0;

    if (n <= 0) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_i32m1_m(m_nz, vacc, 1, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ans = __riscv_vmv_x_s_i32m1_i32(vsum);

    return 1 + (int)ans;
}
