/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5318
 * Dataset record id: teacher::codenet_d35dfcedca18f526_simple_seed::grounded_direct_v1
 * sample_id: codenet_d35dfcedca18f526_simple_seed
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
_Bool check(int n, int p, const int *restrict x) {
    _Bool decided = 0;
    _Bool result = 0;
    for (int i = 0; i < n; ++i) {
        int xi = x[i];
        _Bool match = (xi == p);
        _Bool stop = match || (xi != 0);
        result = (!decided && match) ? 1 : result;
        decided = decided || (!decided && stop);
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool check(int n, int p, const int *restrict x)
{
    if (n <= 0) {
        return 0;
    }

    if (p == 0) {
        return x[0] == 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);

        long first = __riscv_vfirst_m_b32(m_nz, vl);
        if (first >= 0) {
            int xi = x[i + (int)first];
            return xi == p;
        }

        i += (int)vl;
    }

    return 0;
}
