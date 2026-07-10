/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6107
 * Dataset record id: teacher::codenet_725846b35539a731_simple_seed::whitelist_strict_v1
 * sample_id: codenet_725846b35539a731_simple_seed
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
int simple_seed(int n, int p, int *restrict v) {
    if (n <= 0) return 0;

    for (int i = 0; i < n; ++i) {
        v[i] = 0;
    }

    int c = 0;
    int res = 0;
    int done = 0;

    while (!done) {
        int vc = v[c];
        int take = (p == 0);

        p = take ? vc : (p - 1);
        v[c] = take ? 0 : (vc + 1);

        int need_check = (!take) && (p == 0);
        int flg = 1;
        for (int i = 0; i < n; ++i) {
            int bad = need_check && (i != c) && (v[i] > 0);
            flg = bad ? 0 : flg;
        }
        done = need_check && flg;

        int next_c = (c == n - 1) ? 0 : (c + 1);
        c = done ? c : next_c;
        res = done ? res : c;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int p, int *restrict v)
{
    if (n <= 0) return 0;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)v + i, vz, vl);
        i += (int)vl;
    }

    int c = 0;
    int res = 0;
    int done = 0;

    while (!done) {
        int vc = v[c];
        int take = (p == 0);

        p = take ? vc : (p - 1);
        v[c] = take ? 0 : (vc + 1);

        int need_check = (!take) && (p == 0);
        int flg = 1;

        if (need_check) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
            vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

            int base = 0;
            while (base < c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - base));
                vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)v + base, vl);
                vmax = __riscv_vmax_vv_i32m1(vmax, vv, vl);
                base += (int)vl;
            }

            base = c + 1;
            while (base < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - base));
                vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)v + base, vl);
                vmax = __riscv_vmax_vv_i32m1(vmax, vv, vl);
                base += (int)vl;
            }

            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, v0, vlmax);
            int max_other = __riscv_vmv_x_s_i32m1_i32(vred);
            flg = (max_other == 0);
        }

        done = need_check && flg;

        int next_c = (c == n - 1) ? 0 : (c + 1);
        c = done ? c : next_c;
        res = done ? res : c;
    }

    return res;
}
