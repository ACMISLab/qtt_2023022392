/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4220
 * Dataset record id: teacher::codenet_a1db336785ba9c28_simple_seed::grounded_direct_v1
 * sample_id: codenet_a1db336785ba9c28_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void count_simple(const int *a, int r, int c, int *max_value) {
    int sum = 0;
    for (int i = 0; i < c; i++) {
        int x = 0;
        int y = 0;
        for (int j = 0; j < r; j++) {
            if (a[j * c + i]) {
                x++;
            } else {
                y++;
            }
        }
        sum += (x > y) ? x : y;
    }
    if (sum > *max_value) {
        *max_value = sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_simple(const int *a, int r, int c, int *max_value)
{
    int sum = 0;

    if (r > 0 && c > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < c; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vx = vzero;

            for (int j = 0; j < r; ++j) {
                const int32_t *row = (const int32_t *)(a + (size_t)j * (size_t)c + (size_t)i);
                vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
                vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m_nz, vl);
                vx = __riscv_vadd_vv_i32m1(vx, vinc, vl);
            }

            vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
            vint32m1_t vy = __riscv_vsub_vv_i32m1(vr, vx, vl);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(vx, vy, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);

            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        sum = __riscv_vmv_x_s_i32m1_i32(vreduced);
    }

    if (sum > *max_value) {
        *max_value = sum;
    }
}
