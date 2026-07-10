/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6356
 * Dataset record id: teacher::codenet_72cb4c3700521233_simple_seed::skeleton_first_v1
 * sample_id: codenet_72cb4c3700521233_simple_seed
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
int prim(const int *deg, int V) {
    int s = -1;
    for (int i = 0; i < V; ++i) {
        if (deg[i] > 0) {
            s = i;
            break;
        }
    }

    int dst = 0;
    if (s >= 0) {
        dst = deg[s];
    }
    return dst;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prim(const int *deg, int V)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    if (V <= 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)deg;

    for (int i = 0; i < V;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return deg[i + (int)first];
        }
        i += (int)vl;
    }

    return 0;
}
