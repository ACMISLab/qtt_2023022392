/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5995
 * Dataset record id: teacher::codenet_20958db600128376_simple_seed::whitelist_strict_v1
 * sample_id: codenet_20958db600128376_simple_seed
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
void keta(const int *x, int *digits, int n) {
    int i = 0;
    while (i < n) {
        int v = x[i];
        int d = 1;
        d += v >= 10;
        d += v >= 100;
        d += v >= 1000;
        d += v >= 10000;
        d += v >= 100000;
        d += v >= 1000000;
        d += v >= 10000000;
        d += v >= 100000000;
        d += v >= 1000000000;
        digits[i] = d;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void keta(const int *x, int *digits, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;

        m = __riscv_vmsge_vx_i32m1_b32(vx, 10, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 100, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 1000, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 10000, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 100000, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 1000000, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 10000000, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 100000000, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(vx, 1000000000, vl);
        vd = __riscv_vadd_vx_i32m1_m(m, vd, 1, vl);

        __riscv_vse32_v_i32m1((int32_t *)(digits + i), vd, vl);

        i += (int)vl;
    }
}
