/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7111
 * Dataset record id: teacher::codenet_d20ce65e88745bb8_simple_seed::grounded_direct_v1
 * sample_id: codenet_d20ce65e88745bb8_simple_seed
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
void build_simple_table_segment(int *table) {
    table[0] = 33;
    table[1] = 63;
    table[2] = 32;
    for (int k = 0; k < 18; ++k) {
        table[3 + k] = 97 + k;
    }
    table[21] = 115;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_simple_table_segment(int *table)
{
    table[0] = 33;
    table[1] = 63;
    table[2] = 32;

    const int32_t src[18] = {
        97, 98, 99, 100, 101, 102, 103, 104, 105,
        106, 107, 108, 109, 110, 111, 112, 113, 114
    };

    size_t vl = __riscv_vsetvl_e32m8(18);
    vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
    __riscv_vse32_v_i32m8(((int32_t *)table) + 3, v, vl);

    table[21] = 115;
}
