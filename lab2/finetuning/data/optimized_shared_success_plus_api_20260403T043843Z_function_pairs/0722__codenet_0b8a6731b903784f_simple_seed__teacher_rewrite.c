/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0722
 * Dataset record id: teacher::codenet_0b8a6731b903784f_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b8a6731b903784f_simple_seed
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
void simple_seed_loop(const int *restrict inputs, int n, void (*solve_fn)(int)) {
    int i = 0;
    int input = (n > 0) ? inputs[0] : 0;
    while (i < n && input != 0) {
        solve_fn(input);
        ++i;
        input = (i < n) ? inputs[i] : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_loop(const int *restrict inputs, int n, void (*solve_fn)(int))
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(inputs + i), vl);

        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vin, 0, vl);
        long first_zero = __riscv_vfirst_m_b32(mzero, vl);

        size_t count = (first_zero < 0) ? vl : (size_t)first_zero;
        for (size_t j = 0; j < count; ++j) {
            solve_fn(inputs[i + (int)j]);
        }
        i += (int)count;

        if (first_zero >= 0) {
            return;
        }
    }
}
