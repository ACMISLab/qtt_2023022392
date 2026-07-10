/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6238
 * Dataset record id: teacher::codenet_bf9d41e3f405e63a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_bf9d41e3f405e63a_simple_seed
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
int count_column_majority(const int *pan, int r, int c) {
    int cnt = 0;
    for (int j = 0; j < c; j++) {
        int a = 0;
        for (int i = 0; i < r; i++) {
            if (pan[i * c + j] == 1) a++;
        }
        int ano = r - a;
        cnt += (a > ano) ? a : ano;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_column_majority(const int *pan, int r, int c)
{
    if (r <= 0 || c <= 0) return 0;

    int cnt = 0;
    size_t j = 0;
    const size_t cc = (size_t)c;

    while (j < cc) {
        size_t vl = __riscv_vsetvl_e32m1(cc - j);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; ++i) {
            const int32_t *row = (const int32_t *)(pan + (size_t)i * (size_t)c + j);
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            acc = __riscv_vadd_vx_i32m1_m(m, acc, 1, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t ano = __riscv_vsub_vv_i32m1(vr, acc, vl);
        vint32m1_t maj = __riscv_vmax_vv_i32m1(acc, ano, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(maj, vzero, vl);
        cnt += __riscv_vmv_x_s_i32m1_i32(red);

        j += vl;
    }

    return cnt;
}
