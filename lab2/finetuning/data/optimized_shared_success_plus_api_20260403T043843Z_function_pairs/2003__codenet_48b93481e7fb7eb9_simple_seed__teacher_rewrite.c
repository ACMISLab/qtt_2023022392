/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2003
 * Dataset record id: teacher::codenet_48b93481e7fb7eb9_simple_seed::grounded_direct_v1
 * sample_id: codenet_48b93481e7fb7eb9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void init(int h, int w, int *d) {
    for (int i = 0; i < h * w; ++i) {
        d[i] = -1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int h, int w, int *d)
{
    int n = h * w;
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(d + i, v, vl);
        i += (int)vl;
    }
}
