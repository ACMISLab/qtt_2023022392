/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2393
 * Dataset record id: teacher::codenet_56bb1a95aa1c644f_simple_seed::grounded_direct_v1
 * sample_id: codenet_56bb1a95aa1c644f_simple_seed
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
void clear(int h, int *restrict cpdata) {
    for (int i = 0; i < h * 5; ++i) {
        cpdata[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear(int h, int *restrict cpdata)
{
    int n = h * 5;
    if (n <= 0) return;

    int i = 0;
    int32_t *p = (int32_t *)cpdata;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(p + i, vz, vl);
        i += (int)vl;
    }
}
