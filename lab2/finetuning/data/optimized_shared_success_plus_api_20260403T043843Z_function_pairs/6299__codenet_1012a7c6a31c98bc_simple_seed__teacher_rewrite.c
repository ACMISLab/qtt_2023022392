/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6299
 * Dataset record id: teacher::codenet_1012a7c6a31c98bc_simple_seed::skeleton_first_v1
 * sample_id: codenet_1012a7c6a31c98bc_simple_seed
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
int simple_seed(const int *M, int r, int c) {
    int res = 0;
    for (int i = 0; i < c; i++) {
        int on = 0;
        for (int j = 0; j < r; j++) {
            if (M[j * c + i] == 1) {
                on++;
            }
        }
        res += (on > (r - on)) ? on : (r - on);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *M, int r, int c)
{
    if (c <= 0 || r <= 0) {
        return 0;
    }

    int32_t *counts = (int32_t *)__builtin_alloca((size_t)c * sizeof(int32_t));
    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(counts + i, vzero, vl);
        i += (int)vl;
    }

    for (int j = 0; j < r; ++j) {
        const int32_t *row = (const int32_t *)(M + (size_t)j * (size_t)c);
        for (int i = 0; i < c; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + i, vl);
            vbool32_t m_eq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t v01 = __riscv_vmerge_vvm_i32m1(vzeros, vones, m_eq1, vl);

            vint32m1_t vc = __riscv_vle32_v_i32m1(counts + i, vl);
            vc = __riscv_vadd_vv_i32m1(vc, v01, vl);
            __riscv_vse32_v_i32m1(counts + i, vc, vl);
            i += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t von = __riscv_vle32_v_i32m1(counts + i, vl);
        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t voff = __riscv_vsub_vv_i32m1(vr, von, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(von, voff, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmax, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
