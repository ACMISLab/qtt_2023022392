/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2207
 * Dataset record id: teacher::codenet_5021c19fa800ce0d_simple_seed::grounded_direct_v1
 * sample_id: codenet_5021c19fa800ce0d_simple_seed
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
void codenet_simple_seed_v2(int n, int (*restrict block)[5], int *restrict p, int c) {
    for (int i = 0; i < n; ++i) {
        int match = (block[i][3] == block[i][4]);
        int v0 = block[i][0];
        p[c] += match ? v0 : 0;
        block[i][0] = match ? 0 : block[i][0];
        block[i][1] = match ? 0 : block[i][1];
        block[i][2] = match ? 0 : block[i][2];
        block[i][3] = match ? 0 : block[i][3];
        block[i][4] = match ? 0 : block[i][4];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_v2(int n, int (*restrict block)[5], int *restrict p, int c)
{
    if (n <= 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    const long long row_stride = (long long)5 * (long long)sizeof(int32_t);
    int32_t tmp[vlmax];

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int32_t *base = (int32_t *)&block[i][0];

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(base + 0, row_stride, vl);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(base + 3, row_stride, vl);
        vint32m1_t v4 = __riscv_vlse32_v_i32m1(base + 4, row_stride, vl);
        vbool32_t m = __riscv_vmseq_vv_i32m1_b32(v3, v4, vl);

        vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(tmp, z32, vl);
        __riscv_vse32_v_i32m1_m(m, tmp, v0, vl);
        vint32m1_t vsel = __riscv_vle32_v_i32m1((const int32_t *)tmp, vl);
        vint64m2_t w = __riscv_vwadd_vx_i64m2(vsel, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);

        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1_m(m, base + 0, row_stride, zeros, vl);
        __riscv_vsse32_v_i32m1_m(m, base + 1, row_stride, zeros, vl);
        __riscv_vsse32_v_i32m1_m(m, base + 2, row_stride, zeros, vl);
        __riscv_vsse32_v_i32m1_m(m, base + 3, row_stride, zeros, vl);
        __riscv_vsse32_v_i32m1_m(m, base + 4, row_stride, zeros, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    long long add = __riscv_vmv_x_s_i64m1_i64(red);
    p[c] += (int)add;
}
