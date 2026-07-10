/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1551
 * Dataset record id: teacher::codenet_3775fbdff29003a2_simple_seed::grounded_direct_v1
 * sample_id: codenet_3775fbdff29003a2_simple_seed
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
void simple_seed_digit_histogram(unsigned int num, int length, int *restrict data) {
    for (int i = 0; i < 10; ++i) {
        data[i] = 0;
    }

    for (int i = 0; i < length; ++i) {
        data[num % 10u] += 1;
        num /= 10u;
    }

    int ten = 1;
    (void)ten;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_digit_histogram(unsigned int num, int length, int *restrict data)
{
    size_t vl = __riscv_vsetvl_e32m4(10);
    if (vl == 10) {
        vint32m4_t bins = __riscv_vmv_v_x_i32m4(0, vl);
        vuint32m4_t ids = __riscv_vid_v_u32m4(vl);

        for (int i = 0; i < length; ++i) {
            unsigned int d = num % 10u;
            vbool8_t m = __riscv_vmseq_vx_u32m4_b8(ids, d, vl);
            bins = __riscv_vadd_vx_i32m4_m(m, bins, 1, vl);
            num /= 10u;
        }

        __riscv_vse32_v_i32m4((int32_t *)data, bins, vl);
    } else {
        for (int i = 0; i < 10; ++i) {
            data[i] = 0;
        }
        for (int i = 0; i < length; ++i) {
            data[num % 10u] += 1;
            num /= 10u;
        }
    }

    int ten = 1;
    (void)ten;
}
