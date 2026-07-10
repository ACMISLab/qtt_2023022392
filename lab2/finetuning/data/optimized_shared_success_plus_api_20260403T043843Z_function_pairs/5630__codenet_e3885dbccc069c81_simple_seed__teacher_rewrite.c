/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5630
 * Dataset record id: teacher::codenet_e3885dbccc069c81_simple_seed::grounded_direct_v1
 * sample_id: codenet_e3885dbccc069c81_simple_seed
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
void c_free(int *p, int n){
    int i = 0;
    while(i < n){
        *(p + i) = 0;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void c_free(int *p, int n) {
    if (n <= 0) {
        return;
    }

    size_t nn = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(nn);

    size_t i = 0;
    int32_t *base = (int32_t *)p;
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    for (; i + vl <= nn; i += vl) {
        __riscv_vse32_v_i32m1(base + i, vzero, vl);
    }
    for (; i < nn; ++i) {
        base[i] = 0;
    }
}
