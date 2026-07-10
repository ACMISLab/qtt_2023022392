/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3882
 * Dataset record id: teacher::codenet_9480689dc94f8a9d_simple_seed::grounded_direct_v1
 * sample_id: codenet_9480689dc94f8a9d_simple_seed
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
int simple_seed(int *restrict vi, int L) {
    for (int i = 1; i < L; ++i) {
        int x = vi[i];
        int j = i - 1;
        while (j >= 0 && vi[j] > x) {
            vi[j + 1] = vi[j];
            --j;
        }
        vi[j + 1] = x;
    }

    int s = 0;
    int l = 0;
    for (int k = 0; k < L; ++k) {
        s = s * 10 + vi[k];
        l = l * 10 + vi[L - k - 1];
    }

    return l - s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict vi, int L)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 1; i < L; ++i) {
        int x = vi[i];
        int j = i - 1;
        while (j >= 0 && vi[j] > x) {
            --j;
        }
        int insert = j + 1;
        if (insert != i) {
            int k = i - 1;
            while (k - insert + 1 >= (int)vlmax) {
                int start = k - (int)vlmax + 1;
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(vi + start), vlmax);
                __riscv_vse32_v_i32m1((int32_t *)(vi + start + 1), v, vlmax);
                k -= (int)vlmax;
            }
            while (k >= insert) {
                vi[k + 1] = vi[k];
                --k;
            }
            vi[insert] = x;
        }
    }

    int s = 0;
    int l = 0;
    for (int k = 0; k < L; ++k) {
        s = s * 10 + vi[k];
        l = l * 10 + vi[L - k - 1];
    }

    return l - s;
}
