/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3909
 * Dataset record id: teacher::codenet_957925d2d48ce710_simple_seed::grounded_direct_v1
 * sample_id: codenet_957925d2d48ce710_simple_seed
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
int maximize_binary_matrix_score(int r, int c, int a[r][c]) {
    int ret = 0;
    for (int i = 0; i < c; ++i) {
        int sum = 0;
        for (int j = 0; j < r; ++j) {
            int v = a[j][i];
            if (a[j][0] == 0) {
                v = 1 - v;
            }
            sum += v;
        }
        ret += (sum > r - sum) ? sum : (r - sum);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximize_binary_matrix_score(int r, int c, int a[r][c])
{
    int sum[c];

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)&sum[i], vzero, vl);
        i += (int)vl;
    }

    for (int j = 0; j < r; ++j) {
        int flip = (a[j][0] == 0);
        int *row = a[j];

        for (int i = 0; i < c; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));

            vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)&sum[i], vl);
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&row[i], vl);

            vint32m1_t vval;
            if (flip) {
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vval = __riscv_vsub_vv_i32m1(vone, vrow, vl);
            } else {
                vval = vrow;
            }

            vint32m1_t vout = __riscv_vadd_vv_i32m1(vsum, vval, vl);
            __riscv_vse32_v_i32m1((int32_t *)&sum[i], vout, vl);

            i += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vret = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)&sum[i], vl);
        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vt = __riscv_vsub_vv_i32m1(vr, vs, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vs, vt, vl);
        vret = __riscv_vadd_vv_i32m1(vret, vmax, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vret, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
