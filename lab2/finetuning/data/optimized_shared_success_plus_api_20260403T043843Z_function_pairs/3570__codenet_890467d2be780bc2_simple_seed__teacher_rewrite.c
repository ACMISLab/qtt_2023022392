/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3570
 * Dataset record id: teacher::codenet_890467d2be780bc2_simple_seed::grounded_direct_v1
 * sample_id: codenet_890467d2be780bc2_simple_seed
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
int solve(const int *restrict x_tax, const int *restrict y_tax, int S) {
    int maximum = 0;
    for (int i = 1; i < S; ++i) {
        for (int j = 1; j < S; ++j) {
            int sum_x = x_tax[i] + x_tax[j];
            int sum_y = y_tax[i] + y_tax[j];
            int candidate = (sum_x == S) ? sum_y : maximum;
            maximum = (candidate > maximum) ? candidate : maximum;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict x_tax, const int *restrict y_tax, int S)
{
    int maximum = 0;
    if (S <= 1)
        return 0;

    const size_t count = (size_t)(S - 1);
    const size_t vl = __riscv_vsetvl_e32m4(count);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    const vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

    for (int i = 1; i < S; ++i) {
        const int32_t xi = (int32_t)x_tax[i];
        const int32_t yi = (int32_t)y_tax[i];
        vint32m4_t vmax = vzero;

        size_t j = 1;
        while (j < (size_t)S) {
            size_t remaining = (size_t)S - j;
            if (remaining >= vl) {
                const int32_t *xj = (const int32_t *)(x_tax + j);
                const int32_t *yj = (const int32_t *)(y_tax + j);
                vint32m4_t vx = __riscv_vle32_v_i32m4(xj, vl);
                vint32m4_t vy = __riscv_vle32_v_i32m4(yj, vl);
                vint32m4_t sumx = __riscv_vadd_vx_i32m4(vx, xi, vl);
                vbool8_t eq = __riscv_vmseq_vx_i32m4_b8(sumx, (int32_t)S, vl);
                vint32m4_t sumy = __riscv_vadd_vx_i32m4(vy, yi, vl);
                vmax = __riscv_vmax_vv_i32m4_m(eq, vmax, sumy, vl);
                j += vl;
            } else {
                vbool8_t valid = __riscv_vmsltu_vx_u32m4_b8(vid, remaining, vl);
                const int32_t *xj = (const int32_t *)(x_tax + j);
                const int32_t *yj = (const int32_t *)(y_tax + j);
                vint32m4_t vx = __riscv_vle32_v_i32m4_m(valid, xj, vl);
                vint32m4_t vy = __riscv_vle32_v_i32m4_m(valid, yj, vl);
                vint32m4_t sumx = __riscv_vadd_vx_i32m4(vx, xi, vl);
                vbool8_t eq = __riscv_vmseq_vx_i32m4_b8(sumx, (int32_t)S, vl);
                vbool8_t mask = __riscv_vmand_mm_b8(valid, eq, vl);
                vint32m4_t sumy = __riscv_vadd_vx_i32m4(vy, yi, vl);
                vmax = __riscv_vmax_vv_i32m4_m(mask, vmax, sumy, vl);
                break;
            }
        }

        vint32m1_t init = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredmax_vs_i32m4_i32m1(vmax, init, vl);
        int32_t local_max = __riscv_vmv_x_s_i32m1_i32(red);
        if (local_max > maximum)
            maximum = (int)local_max;
    }

    return maximum;
}
