/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3097
 * Dataset record id: teacher::codenet_74d7b5d0147594c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_74d7b5d0147594c2_simple_seed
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
int find_goal_distance_linear(const char *field, const int *d, int n, char g) {
    for (int i = 0; i < n; ++i) {
        if (field[i] == g) {
            return d[i];
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_goal_distance_linear(const char *field, const int *d, int n, char g)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(field + i), vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)g, vl);
        long idx = __riscv_vfirst_m_b8(m, vl);
        if (idx >= 0) {
            return d[i + (int)idx];
        }
        i += (int)vl;
    }

    return -1;
}
