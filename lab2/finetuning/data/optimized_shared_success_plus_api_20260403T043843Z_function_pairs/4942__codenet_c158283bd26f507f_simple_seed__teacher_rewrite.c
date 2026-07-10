/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4942
 * Dataset record id: teacher::codenet_c158283bd26f507f_simple_seed::grounded_direct_v1
 * sample_id: codenet_c158283bd26f507f_simple_seed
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
int simple_seed(int row[restrict static 5], int left) {
    int res = 0;
    int right = left;
    int prev = row[left];

    for (; right < 5 && row[right] && row[right] == prev; ++right) {
    }

    if (right - left >= 3) {
        for (int k = left; k < right; ++k) {
            res += row[k];
            row[k] = 0;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int row[restrict static 5], int left)
{
    int right = left;
    int prev = row[left];

    for (; right < 5 && row[right] && row[right] == prev; ++right) {
    }

    if (right - left >= 3) {
        const int n = right - left;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n);

        const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + left), vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(v, vzero, vl);

        __riscv_vse32_v_i32m1((int32_t *)(row + left), vzero, vl);
        return __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return 0;
}
