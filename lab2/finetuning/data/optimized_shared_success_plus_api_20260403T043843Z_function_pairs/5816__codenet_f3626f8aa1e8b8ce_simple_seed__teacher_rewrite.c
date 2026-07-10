/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5816
 * Dataset record id: teacher::codenet_f3626f8aa1e8b8ce_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3626f8aa1e8b8ce_simple_seed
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
int find_goal_distance(const char *field, const int *dist, int n, char g) {
    int i = 0;
    while (i < n) {
        if (field[i] == g) {
            return dist[i];
        }
        ++i;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_goal_distance(const char *field, const int *dist, int n, char g)
{
    if (n <= 0) {
        return -1;
    }

    const uint8_t *fp = (const uint8_t *)field;
    uint32_t gv = (uint32_t)(uint8_t)g;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint8mf4_t vb = __riscv_vle8_v_u8mf4(fp + i, vl);
        vuint32m1_t v32 = __riscv_vzext_vf4_u32m1(vb, vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(v32, gv, vl);

        long idx = __riscv_vfirst_m_b32(m, vl);
        if (idx >= 0) {
            return dist[i + (int)idx];
        }
        i += (int)vl;
    }

    return -1;
}
