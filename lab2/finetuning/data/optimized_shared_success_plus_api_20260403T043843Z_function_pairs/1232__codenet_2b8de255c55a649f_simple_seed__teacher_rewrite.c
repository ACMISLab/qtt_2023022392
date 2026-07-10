/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1232
 * Dataset record id: teacher::codenet_2b8de255c55a649f_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b8de255c55a649f_simple_seed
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
void MakePrimes(int MAX, int *eratos) {
    int i, j;
    for (i = 0; i < MAX; ++i) {
        eratos[i] = 1;
    }
    if (MAX > 1) {
        eratos[1] = 0;
    }
    for (i = 2; i < MAX; ++i) {
        if (eratos[i]) {
            for (j = i + i; j < MAX; j += i) {
                eratos[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void MakePrimes(int MAX, int *eratos)
{
    int32_t *arr = (int32_t *)eratos;

    int i = 0;
    while (i < MAX) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(MAX - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(arr + i, vone, vl);
        i += (int)vl;
    }

    if (MAX > 1) {
        arr[1] = 0;
    }

    for (i = 2; i < MAX; ++i) {
        if (arr[i]) {
            int j0 = i + i;
            if (j0 < MAX) {
                int count = (MAX - j0 + i - 1) / i;
                ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

                int done = 0;
                while (done < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1(arr + j0 + done * i, byte_stride, vzero, vl);
                    done += (int)vl;
                }
            }
        }
    }
}
