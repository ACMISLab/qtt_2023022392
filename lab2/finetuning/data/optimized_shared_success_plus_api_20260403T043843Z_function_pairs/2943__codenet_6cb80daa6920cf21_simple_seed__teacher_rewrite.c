/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2943
 * Dataset record id: teacher::codenet_6cb80daa6920cf21_simple_seed::grounded_direct_v1
 * sample_id: codenet_6cb80daa6920cf21_simple_seed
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
int find_target_cell(const char *c, int h, int w, int m) {
    int idx = 0;
    int n = h * w;
    char target = (char)('0' + m);
    while (idx < n) {
        if (c[idx] == target) return idx;
        ++idx;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_cell(const char *c, int h, int w, int m)
{
    int idx = 0;
    int n = h * w;
    char target = (char)('0' + m);

    if (n <= 0) return -1;

    const int8_t *p = (const int8_t *)c;
    int8_t t = (int8_t)target;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - idx));
        vint8m1_t v = __riscv_vle8_v_i8m1(p + idx, vl);
        vbool8_t mask = __riscv_vmseq_vx_i8m1_b8(v, t, vl);
        long pos = __riscv_vfirst_m_b8(mask, vl);
        if (pos >= 0) return idx + (int)pos;
        idx += (int)vl;
    }

    return -1;
}
