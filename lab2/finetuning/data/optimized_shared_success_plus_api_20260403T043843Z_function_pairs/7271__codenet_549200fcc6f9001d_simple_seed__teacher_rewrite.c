/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7271
 * Dataset record id: teacher::codenet_549200fcc6f9001d_simple_seed::grounded_direct_v1
 * sample_id: codenet_549200fcc6f9001d_simple_seed
 * split: test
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
void init_triangle_once(int *restrict count, int *restrict triangle, int max_len) {
    static int f = 1;
    if (f) {
        for (int i = 0; i < max_len; ++i) {
            count[i] = max_len;
            triangle[i] = max_len;
        }
        f = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_triangle_once(int *restrict count, int *restrict triangle, int max_len)
{
static int f = 1;
    if (!f) return;

    if (max_len > 0) {
        int i = 0;
        while (i < max_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_len - i));
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)max_len, vl);
            __riscv_vse32_v_i32m1((int32_t *)(count + i), v, vl);
            __riscv_vse32_v_i32m1((int32_t *)(triangle + i), v, vl);
            i += (int)vl;
        }
    }

    f = 0;
}
