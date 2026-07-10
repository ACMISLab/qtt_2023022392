/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2843
 * Dataset record id: teacher::codenet_686a008ac4b6c7e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_686a008ac4b6c7e5_simple_seed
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
void tmp_in(int c_tmp[], int data[], int p, int c, int n) {
    int i;
    for (i = n - c; i < n; ++i) {
        data[i] = c_tmp[i - n + c];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tmp_in(int c_tmp[], int data[], int p, int c, int n)
{
    (void)p;
    if (c <= 0) return;

    int start = n - c;
    int j = 0;
    while (j < c) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(c - j));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(c_tmp + j), vl);
        __riscv_vse32_v_i32m8((int32_t *)(data + start + j), v, vl);
        j += (int)vl;
    }
}
