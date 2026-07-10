/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1538
 * Dataset record id: teacher::codenet_36e563cdad960713_simple_seed::grounded_direct_v1
 * sample_id: codenet_36e563cdad960713_simple_seed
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
void move(int data[], int p, int c, int n) {
    int i;
    for (i = n - p + 1; i < n; ++i) {
        data[i - c] = data[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move(int data[], int p, int c, int n)
{
    int i = n - p + 1;
    if (i >= n) return;
    if (c == 0) return;

    if (c < 0) {
        for (; i < n; ++i) {
            data[i - c] = data[i];
        }
        return;
    }

    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(data + (i - c)), v, vl);
        i += (int)vl;
    }
}
