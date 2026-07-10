/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3421
 * Dataset record id: teacher::codenet_81ca1e1600e5b675_simple_seed::grounded_direct_v1
 * sample_id: codenet_81ca1e1600e5b675_simple_seed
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
void numset(int n, int l, int *restrict num) {
    for (int i = l - 1; i >= 0; --i) {
        int has_n = (n != 0);
        num[i] = has_n ? (n % 10) : 0;
        n = has_n ? (int)(n * 0.1) : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void numset(int n, int l, int *restrict num)
{
    int i = l - 1;
    while (i >= 0 && n != 0) {
        num[i] = n % 10;
        n = (int)((double)n * 0.1);
        --i;
    }

    while (i >= 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));
        int start = i - (int)vl + 1;
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)num + start, vz, vl);
        i = start - 1;
    }
}
