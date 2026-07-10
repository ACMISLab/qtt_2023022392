/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0859
 * Dataset record id: teacher::codenet_149bc636d2b92f77_simple_seed::grounded_direct_v1
 * sample_id: codenet_149bc636d2b92f77_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int fenwick_range_sum(const int *tree, int left, int right) {
    int ret = 0;
    for (int i = right; i >= 1; i -= i & -i) {
        ret += tree[i];
    }
    for (int i = left - 1; i >= 1; i -= i & -i) {
        ret -= tree[i];
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fenwick_range_sum(const int *tree, int left, int right)
{
    const int32_t *tree32 = (const int32_t *)(const void *)tree;

    int32_t buf_r[64];
    int32_t buf_l[64];
    int nr = 0;
    int nl = 0;

    for (int i = right; i >= 1; i -= i & -i) {
        buf_r[nr++] = tree32[i];
    }
    for (int i = left - 1; i >= 1; i -= i & -i) {
        buf_l[nl++] = tree32[i];
    }

    int32_t sum_r = 0;
    if (nr > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)nr);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < nr) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nr - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(buf_r + i, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        __riscv_vse32_v_i32m1(&sum_r, vres, 1);
    }

    int32_t sum_l = 0;
    if (nl > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)nl);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < nl) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nl - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(buf_l + i, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        __riscv_vse32_v_i32m1(&sum_l, vres, 1);
    }

    return (int)(sum_r - sum_l);
}
