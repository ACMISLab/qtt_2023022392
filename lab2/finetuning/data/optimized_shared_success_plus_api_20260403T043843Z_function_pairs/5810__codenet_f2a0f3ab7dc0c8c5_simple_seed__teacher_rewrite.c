/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5810
 * Dataset record id: teacher::codenet_f2a0f3ab7dc0c8c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_f2a0f3ab7dc0c8c5_simple_seed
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
int compute_max_scaled_sum(const int *restrict kouhoX, const int *restrict kouhoY, int index, int y) {
    if (index <= 0) {
        return 0;
    }

    int scale = 100 + y;
    int max_val = (int)(kouhoX[0] * scale / 100) + (int)(kouhoY[0] * scale / 100);

    for (int i = 1; i < index; ++i) {
        int value = (int)(kouhoX[i] * scale / 100) + (int)(kouhoY[i] * scale / 100);
        max_val = (value > max_val) ? value : max_val;
    }

    return max_val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_max_scaled_sum(const int *restrict kouhoX, const int *restrict kouhoY, int index, int y)
{
    if (index <= 0) {
        return 0;
    }

    int32_t scale = (int32_t)(100 + y);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)index);

    int i = 0;
    size_t vl = vlmax;

    vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(kouhoX + i), vl);
    vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(kouhoY + i), vl);
    vint32m1_t px = __riscv_vmul_vx_i32m1(vx, scale, vl);
    vint32m1_t py = __riscv_vmul_vx_i32m1(vy, scale, vl);
    vint32m1_t sx = __riscv_vdiv_vx_i32m1(px, 100, vl);
    vint32m1_t sy = __riscv_vdiv_vx_i32m1(py, 100, vl);
    vint32m1_t vsum = __riscv_vadd_vv_i32m1(sx, sy, vl);
    vint32m1_t vmaxv = vsum;
    i += (int)vl;

    while (i < index) {
        vl = __riscv_vsetvl_e32m1((size_t)(index - i));

        vx = __riscv_vle32_v_i32m1((const int32_t *)(kouhoX + i), vl);
        vy = __riscv_vle32_v_i32m1((const int32_t *)(kouhoY + i), vl);
        px = __riscv_vmul_vx_i32m1(vx, scale, vl);
        py = __riscv_vmul_vx_i32m1(vy, scale, vl);
        sx = __riscv_vdiv_vx_i32m1(px, 100, vl);
        sy = __riscv_vdiv_vx_i32m1(py, 100, vl);
        vsum = __riscv_vadd_vv_i32m1(sx, sy, vl);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vsum, vl);

        i += (int)vl;
    }

    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vmaxv, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, red, 1);
    return (int)out[0];
}
