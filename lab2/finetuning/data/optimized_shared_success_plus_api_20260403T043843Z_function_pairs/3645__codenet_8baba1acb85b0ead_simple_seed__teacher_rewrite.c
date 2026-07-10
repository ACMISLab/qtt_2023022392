/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3645
 * Dataset record id: teacher::codenet_8baba1acb85b0ead_simple_seed::grounded_direct_v1
 * sample_id: codenet_8baba1acb85b0ead_simple_seed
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
int search(const int *map, const int *bit, int R, int C) {
    int sum = 0;
    for (int i = 0; i < C; ++i) {
        int cnt = 0;
        for (int j = 0; j < R; ++j) {
            if ((map[j * C + i] ^ bit[j]) == 0) {
                ++cnt;
            }
        }
        sum += (cnt > R / 2) ? cnt : (R - cnt);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(const int *map, const int *bit, int R, int C)
{
    if (C <= 0 || R <= 0) {
        return 0;
    }

    int sum = 0;
    int i = 0;
    while (i < C) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        const int *rowp = map + i;
        for (int j = 0; j < R; ++j) {
            const vint32m1_t vmap = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);
            const int32_t bitj = (int32_t)bit[j];
            const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vmap, bitj, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(meq, vcnt, 1, vl);
            rowp += C;
        }

        const vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        const vint32m1_t vrcnt = __riscv_vsub_vv_i32m1(vR, vcnt, vl);
        const vint32m1_t vbest = __riscv_vmax_vv_i32m1(vcnt, vrcnt, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vbest, vzero, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(vsum);

        i += (int)vl;
    }

    return sum;
}
