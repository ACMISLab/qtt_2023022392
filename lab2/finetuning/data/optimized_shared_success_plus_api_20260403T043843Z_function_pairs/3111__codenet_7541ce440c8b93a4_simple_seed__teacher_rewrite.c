/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3111
 * Dataset record id: teacher::codenet_7541ce440c8b93a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_7541ce440c8b93a4_simple_seed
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
int clear_consecutive_triples(int *restrict st, int n) {
    int res = 0;
    int cnt = 1;

    if (n <= 0) {
        return 0;
    }

    for (int j = 1; j < n; ++j) {
        if (st[j] == st[j - 1]) {
            ++cnt;
        } else {
            if (cnt >= 3) {
                for (int r = j - cnt; r < j; ++r) {
                    res += st[r];
                    st[r] = 0;
                }
            }
            cnt = 1;
        }
    }

    if (cnt >= 3) {
        for (int r = n - cnt; r < n; ++r) {
            res += st[r];
            st[r] = 0;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_consecutive_triples(int *restrict st, int n)
{
    int cnt = 1;

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 1; j < n; ++j) {
        if (st[j] == st[j - 1]) {
            ++cnt;
        } else {
            if (cnt >= 3) {
                int start = j - cnt;
                int end = j;
                for (int i = start; i < end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(st + i), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(st + i), vzero, vl);
                    i += (int)vl;
                }
            }
            cnt = 1;
        }
    }

    if (cnt >= 3) {
        int start = n - cnt;
        int end = n;
        for (int i = start; i < end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(st + i), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            __riscv_vse32_v_i32m1((int32_t *)(st + i), vzero, vl);
            i += (int)vl;
        }
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vres, 1);
    return (int)tmp[0];
}
