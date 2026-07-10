/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5377
 * Dataset record id: teacher::codenet_d5d8ef88f26e526a_variant_a::grounded_direct_v1
 * sample_id: codenet_d5d8ef88f26e526a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int relax_minplus_block(int rows, int cols, int stride, const int *row_term, const int *col_term, int *accum, int inf)
{
    int changed = 0;
    for (int r = 0; r < rows; ++r) {
        int a = row_term[r];
        if (a >= inf) {
            continue;
        }

        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            int b = col_term[c];
            if (b >= inf) {
                continue;
            }

            int candidate = a + b;
            int idx = base + c;
            if (candidate < accum[idx]) {
                accum[idx] = candidate;
                changed++;
            }
        }
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_minplus_block(int rows, int cols, int stride, const int *row_term, const int *col_term, int *accum, int inf)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vchanged = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int a = row_term[r];
        if (a >= inf) {
            continue;
        }

        int base = r * stride;
        const int *col_ptr = col_term;
        int *acc_ptr = accum + base;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t vb = __riscv_vle32_v_i32m1(col_ptr + c, vl);
            vbool32_t b_ok = __riscv_vmslt_vx_i32m1_b32(vb, inf, vl);

            vint32m1_t vacc = __riscv_vle32_v_i32m1(acc_ptr + c, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vb, a, vl);
            vbool32_t cand_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vacc, vl);
            vbool32_t update = __riscv_vmand_mm_b32(b_ok, cand_lt, vl);

            __riscv_vse32_v_i32m1_m(update, acc_ptr + c, vcand, vl);
            vchanged = __riscv_vadd_vx_i32m1_m(update, vchanged, 1, vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vchanged, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
