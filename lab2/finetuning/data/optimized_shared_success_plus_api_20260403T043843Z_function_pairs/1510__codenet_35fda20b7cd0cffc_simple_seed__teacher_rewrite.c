/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1510
 * Dataset record id: teacher::codenet_35fda20b7cd0cffc_simple_seed::grounded_direct_v1
 * sample_id: codenet_35fda20b7cd0cffc_simple_seed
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
int simple_seed(int row, int tate, int yoko, const int sum[][2]) {
    int ans = 0;
    if (row == tate) {
        for (int i = 0; i < yoko; i++) {
            ans += (sum[i][0] > sum[i][1]) ? sum[i][0] : sum[i][1];
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int row, int tate, int yoko, const int sum[][2])
{
    if (row != tate || yoko <= 0) return 0;

    const ptrdiff_t stride = (ptrdiff_t)sizeof(sum[0]);
    const size_t n = (size_t)yoko;

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    int vlmax_i = (int)vlmax;
    if (vlmax_i <= 0) {
        int ans = 0;
        for (int i = 0; i < yoko; ++i) {
            int a = sum[i][0];
            int b = sum[i][1];
            ans += (a > b) ? a : b;
        }
        return ans;
    }

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int ans = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    size_t i = 0;
    size_t full_end = n - (n % (size_t)vlmax_i);
    for (; i < full_end; i += (size_t)vlmax_i) {
        const int32_t *p0 = (const int32_t *)&sum[i][0];
        const int32_t *p1 = (const int32_t *)&sum[i][1];

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(p0, stride, vlmax);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(p1, stride, vlmax);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(v0, v1, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmax, vlmax);
    }

    vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    ans = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    for (; i < n; ++i) {
        int a = sum[i][0];
        int b = sum[i][1];
        ans += (a > b) ? a : b;
    }
    return ans;
}
