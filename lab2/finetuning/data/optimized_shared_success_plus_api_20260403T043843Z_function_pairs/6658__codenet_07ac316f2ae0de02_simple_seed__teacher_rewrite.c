/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6658
 * Dataset record id: teacher::codenet_07ac316f2ae0de02_simple_seed::grounded_direct_v1
 * sample_id: codenet_07ac316f2ae0de02_simple_seed
 * split: val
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
void add_one(const int *src, int *dst, int n) {
    int i = 0;
    while (i < n) {
        *(dst + i) = *(src + i) + 1;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add_one(const int *src, int *dst, int n)
{
    size_t i = 0;
    size_t nn = (n <= 0) ? 0u : (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m8(nn - i);
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(src + i), vl);
        v = __riscv_vadd_vx_i32m8(v, 1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(dst + i), v, vl);
        i += vl;
    }
}
