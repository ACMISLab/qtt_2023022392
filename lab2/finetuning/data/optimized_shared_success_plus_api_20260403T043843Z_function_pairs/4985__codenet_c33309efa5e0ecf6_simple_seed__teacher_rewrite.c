/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4985
 * Dataset record id: teacher::codenet_c33309efa5e0ecf6_simple_seed::grounded_direct_v1
 * sample_id: codenet_c33309efa5e0ecf6_simple_seed
 * split: train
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
int find_next_power_distance(const char *field, const int *d, int n, int power) {
    int i;
    for (i = 0; i < n; ++i) {
        if (field[i] - '0' == power) {
            return d[i];
        }
    }
    return 1000000000;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_next_power_distance(const char *field, const int *d, int n, int power)
{
    if (n <= 0)
        return 1000000000;

    const int target = power + '0';

    if ((char)-1 < 0)
    {
        if (target < -128 || target > 127)
            return 1000000000;

        const int8_t t8 = (int8_t)target;
        size_t i = 0;
        while (i < (size_t)n)
        {
            size_t vl = __riscv_vsetvl_e8m1((size_t)n - i);
            vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)(field + i), vl);
            vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, t8, vl);
            long pos = __riscv_vfirst_m_b8(m, vl);
            if (pos >= 0)
                return d[(int)i + (int)pos];
            i += vl;
        }
    }
    else
    {
        if (target < 0 || target > 255)
            return 1000000000;

        const uint8_t t8 = (uint8_t)target;
        size_t i = 0;
        while (i < (size_t)n)
        {
            size_t vl = __riscv_vsetvl_e8m1((size_t)n - i);
            vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(field + i), vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, t8, vl);
            long pos = __riscv_vfirst_m_b8(m, vl);
            if (pos >= 0)
                return d[(int)i + (int)pos];
            i += vl;
        }
    }

    return 1000000000;
}
