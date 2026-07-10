/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1623
 * Dataset record id: teacher::codenet_39e231680b8c8b84_simple_seed::grounded_direct_v1
 * sample_id: codenet_39e231680b8c8b84_simple_seed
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
void update_dp2_odd_items(const int *restrict p, int *restrict dp2, int SIZE, int N) {
    for (int i = 1; i <= SIZE; ++i) {
        int m = p[i];
        if (m % 2 != 0) {
            for (int j = m; j <= N; ++j) {
                int candidate = dp2[j - m] + 1;
                dp2[j] = (dp2[j] < candidate) ? dp2[j] : candidate;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp2_odd_items(const int *restrict p, int *restrict dp2, int SIZE, int N)
{
    for (int i = 1; i <= SIZE; ++i) {
        int m = p[i];
        if ((m & 1) == 0) continue;

        if (m <= 0) {
            for (int j = m; j <= N; ++j) {
                int candidate = dp2[j - m] + 1;
                dp2[j] = (dp2[j] < candidate) ? dp2[j] : candidate;
            }
            continue;
        }

        int j = m;
        int32_t *dst32 = (int32_t *)(dp2 + j);
        const int32_t *src32 = (const int32_t *)(dp2 + (j - m));
        while (j <= N) {
            size_t avl = (size_t)(N - j + 1);
            if ((size_t)m < avl) avl = (size_t)m;
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vprev = __riscv_vle32_v_i32m1(src32, vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1(src32 + m, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
            vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);

            __riscv_vse32_v_i32m1(dst32, vout, vl);
            j += (int)vl;
            src32 += vl;
            dst32 += vl;
        }
    }
}
