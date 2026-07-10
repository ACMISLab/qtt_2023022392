/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2639
 * Dataset record id: teacher::codenet_6066fd77dbd9b935_simple_seed::grounded_direct_v1
 * sample_id: codenet_6066fd77dbd9b935_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int find_next_unvisited(const char *s, int *used, int h, int w, char target) {
    int idx = 0;
    int total = h * w;
    while (idx < total) {
        if (s[idx] == target && !used[idx]) {
            used[idx] = 1;
            return idx;
        }
        ++idx;
    }
    return 1000000000;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_next_unvisited(const char *s, int *used, int h, int w, char target)
{
    int idx = 0;
    int total = h * w;
    const int8_t tgt = (int8_t)target;

    while (idx < total) {
        size_t remaining = (size_t)(total - idx);
        size_t vl = __riscv_vsetvl_e8m1(remaining);

        vint8m1_t vs = __riscv_vle8_v_i8m1((const int8_t *)(s + idx), vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(vs, tgt, vl);

        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos < 0) {
            idx += (int)vl;
            continue;
        }

        int k = idx + (int)pos;
        if (!used[k]) {
            used[k] = 1;
            return k;
        }

        idx = k + 1;
    }

    return 1000000000;
}
