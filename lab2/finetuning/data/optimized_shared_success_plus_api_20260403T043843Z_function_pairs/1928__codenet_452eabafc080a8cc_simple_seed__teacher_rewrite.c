/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1928
 * Dataset record id: teacher::codenet_452eabafc080a8cc_simple_seed::grounded_direct_v1
 * sample_id: codenet_452eabafc080a8cc_simple_seed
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
int build_number_from_counts(int l, int *restrict s)
{
    int p = 9;
    int res = 0;
    for (int i = 0; i < l; ++i)
    {
        for (; s[p] == 0; --p)
        {
        }
        res = res * 10 + p;
        --s[p];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_number_from_counts(int l, int *restrict s)
{
    if (l <= 0) {
        return 0;
    }

    static const int32_t pow10_arr[9] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
    };

    int64_t res = 0;
    int remaining = l;

    for (int d = 9; d >= 0 && remaining > 0; --d) {
        int cnt = s[d];
        if (cnt <= 0) {
            continue;
        }

        int use = (cnt < remaining) ? cnt : remaining;
        s[d] = cnt - use;
        remaining -= use;

        while (use > 0) {
            size_t avl = (size_t)((use < 9) ? use : 9);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vp = __riscv_vle32_v_i32m1(pow10_arr, vl);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(
                vp, __riscv_vmv_v_x_i32m1(0, vl), vl);
            int32_t geom = __riscv_vmv_x_s_i32m1_i32(vsum);
            int64_t pow10 = (int64_t)pow10_arr[vl - 1] * 10;

            res = res * pow10 + (int64_t)d * (int64_t)geom;

            use -= (int)vl;
        }
    }

    return (int)res;
}
