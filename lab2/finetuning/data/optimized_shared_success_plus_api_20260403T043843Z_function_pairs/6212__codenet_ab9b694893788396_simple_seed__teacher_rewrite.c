/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6212
 * Dataset record id: teacher::codenet_ab9b694893788396_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ab9b694893788396_simple_seed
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
int consume_target_linear(char *maze, int l, int w, int times) {
    int idx = 0;
    int total = l * w;
    char target = (char)('1' + times);
    while (idx < total) {
        if (maze[idx] == target) {
            maze[idx] = '.';
            return idx;
        }
        ++idx;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int consume_target_linear(char *maze, int l, int w, int times)
{
    int idx = 0;
    int total = l * w;
    char target = (char)('1' + times);

    while (idx < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - idx));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)maze + (size_t)idx, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)target, vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            int at = idx + (int)first;
            maze[at] = '.';
            return at;
        }
        idx += (int)vl;
    }

    return -1;
}
