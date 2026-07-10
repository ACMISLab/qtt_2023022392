/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7202
 * Dataset record id: teacher::codenet_f41d3114d48082cb_simple_seed::whitelist_strict_v1
 * sample_id: codenet_f41d3114d48082cb_simple_seed
 * split: val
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
int simple_seed(const int *b, int R, int C) {
    int tmp = 0;
    for (int i = 0; i < C; i++) {
        int num = 0;
        for (int j = 0; j < R; j++) {
            if (b[j * C + i]) num++;
        }
        tmp += (num > R - num) ? num : (R - num);
    }
    return tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *b, int R, int C)
{
    int tmp = 0;

    for (int i = 0; i < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vl);

        for (int j = 0; j < R; j++) {
            const int32_t *base = (const int32_t *)(b + (int64_t)j * (int64_t)C + i);
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vcnt = __riscv_vadd_vx_u32m1_m(m, vcnt, 1, vl);
        }

        vuint32m1_t vR = __riscv_vmv_v_x_u32m1((uint32_t)R, vl);
        vuint32m1_t vother = __riscv_vsub_vv_u32m1(vR, vcnt, vl);
        vuint32m1_t vmax = __riscv_vmaxu_vv_u32m1(vcnt, vother, vl);

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vmax, vzero, vl);
        tmp += (int)__riscv_vmv_x_s_u32m1_u32(vred);

        i += (int)vl;
    }

    return tmp;
}
