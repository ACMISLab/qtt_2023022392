/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6383
 * Dataset record id: teacher::codenet_a3e904152ebdc73a_simple_seed::skeleton_first_v1
 * sample_id: codenet_a3e904152ebdc73a_simple_seed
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
int build_flipped_table_and_count_ones(const int *osenbei, int *table, int R, int C, unsigned int mask) {
    int r = 0;
    for (int idx = 0; idx < R * C; idx++) {
        int row = idx / C;
        int v = osenbei[idx];
        if (mask & (1u << row)) {
            v = !v;
        }
        table[idx] = v;
        r += v;
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_flipped_table_and_count_ones(const int *osenbei, int *table, int R, int C, unsigned int mask)
{
    int r = 0;
    if (R <= 0 || C <= 0) return 0;

    const int32_t *in_base = (const int32_t *)osenbei;
    int32_t *out_base = (int32_t *)table;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);

    for (int row = 0; row < R; row++) {
        const int idx0 = row * C;
        const int flip = (mask & (1u << row)) != 0;

        const int32_t *in = in_base + idx0;
        int32_t *out = out_base + idx0;
        int remaining = C;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(in, vl);

            if (flip) {
                const vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                const vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                v = __riscv_vmerge_vxm_i32m1(zeros, 1, is_zero, vl);
            }

            __riscv_vse32_v_i32m1(out, v, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

            in += vl;
            out += vl;
            remaining -= (int)vl;
        }

        const vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vlmax);
        r += (int)__riscv_vmv_x_s_i32m1_i32(red);
    }

    return r;
}
