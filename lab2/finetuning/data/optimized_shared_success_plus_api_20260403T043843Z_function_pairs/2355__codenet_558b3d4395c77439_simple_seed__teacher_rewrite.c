/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2355
 * Dataset record id: teacher::codenet_558b3d4395c77439_simple_seed::grounded_direct_v1
 * sample_id: codenet_558b3d4395c77439_simple_seed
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
int find_target_in_level(const int *q, int ql, int target, int level) {
    level++;
    for (int i = 0; i < ql; ++i) {
        if (q[i] == target) {
            return level;
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_in_level(const int *q, int ql, int target, int level)
{
    level++;

    for (int i = 0; i < ql; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(ql - i));
        vint32m1_t vq = __riscv_vle32_v_i32m1((const int32_t *)(q + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vq, target, vl);
        long pos = __riscv_vfirst_m_b32(m, vl);
        if (pos >= 0) {
            return level;
        }

        i += (int)vl;
    }

    return -1;
}
