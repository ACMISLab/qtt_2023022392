/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1358
 * Dataset record id: teacher::codenet_30bd91b520b5fe30_simple_seed::grounded_direct_v1
 * sample_id: codenet_30bd91b520b5fe30_simple_seed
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
int diff_weighted_reverse(const int *restrict vals, int l) {
    int max = 0;
    int min = 0;
    int d = 1;
    for (int i = 0; i < l; ++i) {
        max += d * vals[i];
        min += d * vals[l - i - 1];
        d *= 10;
    }
    return max - min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int diff_weighted_reverse(const int *restrict vals, int l)
{
    if (l <= 0) return 0;

    if (l > 10) {
        int max = 0;
        int min = 0;
        int d = 1;
        for (int i = 0; i < l; ++i) {
            max += d * vals[i];
            min += d * vals[l - i - 1];
            d *= 10;
        }
        return max - min;
    }

    static const int32_t pow10[10] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000};

    const int32_t *p = (const int32_t *)vals;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
    vint32m1_t vacc_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_min = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < l) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));

        vint32m1_t vvals_f = __riscv_vle32_v_i32m1(p + i, vl);

        const int32_t *base_r = p + (l - i - 1);
        ptrdiff_t stride = -(ptrdiff_t)sizeof(int32_t);
        vint32m1_t vvals_r = __riscv_vlse32_v_i32m1(base_r, stride, vl);

        vint32m1_t vw = __riscv_vle32_v_i32m1(pow10 + i, vl);

        vint32m1_t vprod_max = __riscv_vmul_vv_i32m1(vvals_f, vw, vl);
        vint32m1_t vprod_min = __riscv_vmul_vv_i32m1(vvals_r, vw, vl);

        vacc_max = __riscv_vadd_vv_i32m1(vacc_max, vprod_max, vl);
        vacc_min = __riscv_vadd_vv_i32m1(vacc_min, vprod_min, vl);

        i += (int)vl;
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red_max = __riscv_vredsum_vs_i32m1_i32m1(vacc_max, z, vlmax);
    vint32m1_t red_min = __riscv_vredsum_vs_i32m1_i32m1(vacc_min, z, vlmax);

    int32_t tmp;
    __riscv_vse32_v_i32m1(&tmp, red_max, 1);
    int max = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, red_min, 1);
    int min = (int)tmp;

    return max - min;
}
