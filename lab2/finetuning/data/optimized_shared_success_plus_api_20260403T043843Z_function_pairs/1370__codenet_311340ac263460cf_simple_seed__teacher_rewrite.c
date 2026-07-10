/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1370
 * Dataset record id: teacher::codenet_311340ac263460cf_simple_seed::grounded_direct_v1
 * sample_id: codenet_311340ac263460cf_simple_seed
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
void solve(int n, int m, const int *restrict ta, const int *restrict ha, int *restrict out) {
    int sumTa = 0;
    int sumHa = 0;
    for (int i = 0; i < n; ++i) sumTa += ta[i];
    for (int i = 0; i < m; ++i) sumHa += ha[i];
    for (int i = 0; i < n; ++i) {
        out[i] = ta[i] + sumHa - sumTa;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int n, int m, const int *restrict ta, const int *restrict ha, int *restrict out)
{
    int32_t sumTa = 0;
    int32_t sumHa = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    {
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ta + i), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            i += (int)vl;
        }
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        sumTa = __riscv_vmv_x_s_i32m1_i32(red);
    }

    {
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int i = 0; i < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ha + i), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            i += (int)vl;
        }
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        sumHa = __riscv_vmv_x_s_i32m1_i32(red);
    }

    int32_t delta = (int32_t)(sumHa - sumTa);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vta = __riscv_vle32_v_i32m1((const int32_t *)(ta + i), vl);
        vint32m1_t vout = __riscv_vadd_vx_i32m1(vta, delta, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        i += (int)vl;
    }
}
