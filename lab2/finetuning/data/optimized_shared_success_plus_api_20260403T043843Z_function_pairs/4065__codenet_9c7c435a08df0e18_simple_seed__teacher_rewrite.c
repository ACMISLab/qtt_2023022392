/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4065
 * Dataset record id: teacher::codenet_9c7c435a08df0e18_simple_seed::grounded_direct_v1
 * sample_id: codenet_9c7c435a08df0e18_simple_seed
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
void init_num(int *num, int s) {
    int side = s + 1;
    for (int k = 0; k < side * side; ++k) {
        *(num + k) = -1;
    }
    *(num + side + 1) = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_num(int *num, int s)
{
    int side = s + 1;
    int total = side * side;

    if (total > 0) {
        int i = 0;
        int32_t *p = (int32_t *)num;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(p + i, vneg1, vl);
            i += (int)vl;
        }
    }

    *(num + side + 1) = 1;
}
