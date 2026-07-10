/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7237
 * Dataset record id: teacher::codenet_0a371766c40870b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_0a371766c40870b8_simple_seed
 * split: test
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
int compute_column_match_majority(const unsigned char *map, const unsigned char *bit, int R, int C) {
    int sum = 0;
    for (int i = 0; i < C; ++i) {
        int bias = 0;
        for (int j = 0; j < R; ++j) {
            bias += (((*(map + j * C + i)) ^ (*(bit + j))) == 0) ? 1 : -1;
        }
        sum += (R + (bias < 0 ? -bias : bias)) / 2;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_column_match_majority(const unsigned char *map, const unsigned char *bit, int R, int C)
{
    if (C <= 0) return 0;
    if (R <= 0) return (R / 2) * C;

    int sum = 0;
    for (int i = 0; i < C;) {
        const size_t vl = __riscv_vsetvl_e8m1((size_t)(C - i));
        vuint32m4_t vcnt = __riscv_vmv_v_x_u32m4(0, vl);

        for (int j = 0; j < R; ++j) {
            const unsigned char bj = bit[j];
            const unsigned char *row = map + (size_t)j * (size_t)C + (size_t)i;

            const vuint8m1_t vmap = __riscv_vle8_v_u8m1(row, vl);
            const vuint8m1_t vb = __riscv_vmv_v_x_u8m1(bj, vl);
            const vbool8_t meq = __riscv_vmseq_vv_u8m1_b8(vmap, vb, vl);
            vcnt = __riscv_vadd_vx_u32m4_m(meq, vcnt, 1u, vl);
        }

        const vuint32m4_t vR = __riscv_vmv_v_x_u32m4((uint32_t)R, vl);
        const vuint32m4_t vm = __riscv_vsub_vv_u32m4(vR, vcnt, vl);
        const vuint32m4_t vmax = __riscv_vmaxu_vv_u32m4(vcnt, vm, vl);

        const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        const vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vmax, vzero, vl);
        sum += (int)__riscv_vmv_x_s_u32m1_u32(red);

        i += (int)vl;
    }

    return sum;
}
