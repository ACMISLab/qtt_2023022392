/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0778
 * Dataset record id: teacher::codenet_0fbf9308014f6fd6_simple_seed::grounded_direct_v1
 * sample_id: codenet_0fbf9308014f6fd6_simple_seed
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
int simple_seed(int n, int p, int *restrict st) {
    for (int i = 0; i < n; ++i) {
        st[i] = 0;
    }

    int t = 0;
    const int all = p;
    int done = 0;

    while (!done) {
        int has_p = (p != 0);
        st[t] += has_p;
        p -= has_p;

        int take_back = 1 - has_p;
        int recovered = st[t] * take_back;
        p += recovered;
        st[t] *= has_p;

        done = take_back && (p == all);
        t = done ? t : (t + 1) % n;
    }

    return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int p, int *restrict st)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)st + i, vz, vl);
        i += (int)vl;
    }

    int t = 0;
    const int all = p;
    int done = 0;

    while (!done) {
        if (p == 0) {
            int recovered = st[t];
            p += recovered;
            st[t] = 0;

            done = (p == all);
            if (!done) {
                t += 1;
                if (t == n) t = 0;
            }
            continue;
        }

        if (p > 0) {
            int chunk = p;
            int remain_in_row = n - t;
            if (chunk > remain_in_row) chunk = remain_in_row;

            for (int off = 0; off < chunk; ) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(chunk - off));
                vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)st + t + off, vl);
                v = __riscv_vadd_vx_i32m8(v, 1, vl);
                __riscv_vse32_v_i32m8((int32_t *)st + t + off, v, vl);
                off += (int)vl;
            }

            p -= chunk;
            t += chunk;
            if (t == n) t = 0;
        } else {
            st[t] += 1;
            p -= 1;
            t += 1;
            if (t == n) t = 0;
        }
    }

    return t;
}
