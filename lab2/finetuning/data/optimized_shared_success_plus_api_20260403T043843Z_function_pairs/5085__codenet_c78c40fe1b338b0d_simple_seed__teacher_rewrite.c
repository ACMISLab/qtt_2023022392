/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5085
 * Dataset record id: teacher::codenet_c78c40fe1b338b0d_simple_seed::grounded_direct_v1
 * sample_id: codenet_c78c40fe1b338b0d_simple_seed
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
void init(int in, int w, int last_start, int *start, int *queue_size, int *a) {
    int i = 0;
    *start = last_start;
    while (*queue_size > 0) {
        --(*queue_size);
    }
    while (i < w) {
        a[i] = in;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int in, int w, int last_start, int *start, int *queue_size, int *a)
{
    *start = last_start;

    int qs = *queue_size;
    if (qs > 0) qs = 0;
    *queue_size = qs;

    if (w <= 0) return;

    int i = 0;
    while (i < w) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(w - i));
        vint32m8_t vin = __riscv_vmv_v_x_i32m8(in, vl);
        __riscv_vse32_v_i32m8(a + i, vin, vl);
        i += (int)vl;
    }
}
