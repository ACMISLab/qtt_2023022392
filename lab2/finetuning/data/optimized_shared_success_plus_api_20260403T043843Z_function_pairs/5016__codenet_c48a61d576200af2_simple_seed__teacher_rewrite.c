/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5016
 * Dataset record id: teacher::codenet_c48a61d576200af2_simple_seed::grounded_direct_v1
 * sample_id: codenet_c48a61d576200af2_simple_seed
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
void simple_seed(int x, int keta, char *restrict a) {
    for (int i = 0; i < 7; ++i) {
        a[i] = 0;
    }
    a[keta] = 0;
    int pnt = 0;
    while (x) {
        a[pnt++] = (char)((x % 10) + '0');
        x /= 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int x, int keta, char *restrict a)
{
    size_t vl = __riscv_vsetvl_e8m1((size_t)7);
    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
    __riscv_vse8_v_u8m1((uint8_t *)a, vzero, vl);

    a[keta] = 0;

    int pnt = 0;
    while (x) {
        a[pnt++] = (char)((x % 10) + '0');
        x /= 10;
    }
}
